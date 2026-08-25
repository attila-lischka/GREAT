"""
summarize_validation_losses.py

Extends the repo's `visualize_validation_losses.py` idea: instead of one plot
per training run, this produces ONE overlay plot per (problem, distribution)
combination, with every matching model's validation-loss curve drawn on top
of each other.

Problems:      TSP, CVRP, OP
Distributions: EUC, XASY, TMAT     (MIX runs are skipped on purpose, since the
                                     request was for a 3x3 grid)

=> 3 x 3 = 9 plots in total, saved as PNGs.

How it finds the data
----------------------
Every finished training run in `final_models/{TSP_RL,CVRP_RL,OP_RL}/` has a
matching `training_<timestamp>.txt` file. That file has a header of
`key >>> value` lines -- including `problem >>> TSP` and
`data_distribution >>> EUC` -- followed (after a blank line) by a final line:

    Validation loss:[8291.03, 8234.55, ...]

This script parses the header to know which (problem, distribution) bucket a
run belongs to, and reuses the same "strip everything that isn't a digit or a
dot" trick as the original script to parse the loss values from the last
line.

What "Validation loss" actually is
-----------------------------------
Despite the name, the numbers on that last line are NOT a loss in the usual
ML sense. Looking at `val_loop` in `train.py` (and the `get_tour` methods in
`great/models/{tsp,cvrp,op}_model.py`):

  - For each validation batch, `model.get_tour(...)` returns the *average*
    tour length (TSP/CVRP) or collected prize (OP) across that batch.
    TSP/CVRP negate the RL reward (`-max_reward...`) because reward = -cost
    and we want cost; OP does NOT negate, since reward = prize directly.
  - `val_loop` then multiplies that per-batch average back up by
    `num_instances` and accumulates it across all batches:

        total_vloss += vloss * num_instances   # (RL task)

    So the value written out per epoch is the SUM of tour length / route
    cost / collected prize over the *entire* validation set, not an average.
  - The validation set size is hardcoded to 1000 instances in
    `get_valdataset` (`great/utils/utils.py`, `dataset_size=1000`),
    regardless of the config's own `dataset_size` (which only controls the
    training data). This is true for every run here since they're all
    trained with `task: RL`.

To turn this into a directly interpretable metric, this script divides every
value by `VALIDATION_SET_SIZE` (1000) to get the **average tour length per
instance** (TSP/CVRP) or **average prize collected per instance** (OP).

The header also tells us the model architecture via the `matnet`,
`pointerformer`, and `nodeless` boolean fields, which is used for the legend
label instead of the run's timestamp:

    matnet=True                    -> "MatNet"
    pointerformer=True             -> "Pointerformer"
    nodeless=True  (else)          -> "GREAT NF"
    nodeless=False (else)          -> "GREAT NB"

Usage
-----
    python summarize_validation_losses.py

Optionally override the folder that is searched for `training_*.txt` files
(defaults to `great.utils.constants.FINAL_MODEL_PATH`, mirroring the
original script) via --root:

    python summarize_validation_losses.py --root /path/to/final_models
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict
from typing import Optional

import matplotlib.pyplot as plt

# Bigger fonts across all plots (title, axis labels, tick labels, legend).
# Applied globally right after importing pyplot so every figure created
# below picks it up automatically.
plt.rcParams.update(
    {
        "font.size": 22,
        "axes.titlesize": 24,
        "axes.labelsize": 22,
        "legend.fontsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
    }
)

try:
    from great.utils.constants import FINAL_MODEL_PATH
except ImportError:
    # Fallback so the script can still run outside the repo's env; can be
    # overridden with --root anyway.
    FINAL_MODEL_PATH = "final_models"

PROBLEMS = ["TSP", "CVRP", "OP"]
DISTRIBUTIONS = ["EUC", "XASY", "TMAT"]

# training txt files live directly under these subfolders of final_models
MODEL_SUBFOLDERS = ["TSP_RL", "CVRP_RL", "OP_RL"]

# Fixed colors per model architecture so e.g. "GREAT NB" is always the same
# color across all 9 plots, regardless of which/how many other model types
# are present in a given (problem, distribution) bucket (Pointerformer only
# shows up for EUC, TMAT/XASY only have GREAT NB/NF + MatNet, etc.).
MODEL_COLORS = {
    "GREAT NB": "tab:blue",
    "GREAT NF": "tab:orange",
    "MatNet": "tab:green",
    "Pointerformer": "tab:red",
}
DEFAULT_COLOR = "tab:gray"  # fallback for any unrecognized model type

# Validation datasets are hardcoded to this many instances in
# great/utils/utils.py:get_valdataset (dataset_size=1000), independent of
# the training dataset_size in the run's config/header. The raw "Validation
# loss" values are the SUM over this many instances, so dividing by it gives
# the average tour length / route cost / prize per instance.
VALIDATION_SET_SIZE = 1000


def parse_header(lines: list[str]) -> dict[str, str]:
    """Parse the `key >>> value` header lines into a dict."""
    header = {}
    for line in lines:
        if ">>>" in line:
            key, _, value = line.partition(">>>")
            header[key.strip()] = value.strip()
    return header


def parse_bool(value: Optional[str]) -> bool:
    """Header booleans are stored as the string 'True'/'False'."""
    return str(value).strip().lower() == "true"


def determine_model_type(header: dict[str, str]) -> str:
    """Map the matnet / pointerformer / nodeless header flags to a
    human-readable model type for the legend.
    """
    if parse_bool(header.get("matnet")):
        return "MatNet"
    if parse_bool(header.get("pointerformer")):
        return "Pointerformer"
    if parse_bool(header.get("nodeless")):
        return "GREAT NF"
    return "GREAT NB"


def get_val_losses_from_lines(lines: list[str]) -> list[float]:
    """Same parsing logic as the original visualize_validation_losses.py:
    take the last non-empty line, drop the leading label token, strip
    everything that isn't a digit or a dot from each remaining token, and
    cast to float.
    """
    non_empty = [li for li in lines if li.strip()]
    last_line = non_empty[-1]
    tokens = last_line.split()[1:]  # drop "Validation" label token
    tokens = [re.sub(r"[^\d.]", "", tok) for tok in tokens]
    tokens = [tok for tok in tokens if tok not in ("", ".")]
    return [float(tok) for tok in tokens]


def collect_runs(
    root: str,
) -> dict[tuple[str, str], list[tuple[str, str, list[float]]]]:
    """Walk final_models/{TSP_RL,CVRP_RL,OP_RL} and bucket every
    training_*.txt run by (problem, distribution).

    Returns: {(problem, distribution): [(legend_label, model_type, loss_list), ...]}

    `model_type` is kept separate from `legend_label` (which may have a
    "#1"/"#2" suffix appended for disambiguation) so plotting code can still
    look up a consistent color per architecture.
    """
    # Collect raw (model_type, losses) tuples per bucket first, so we can
    # disambiguate duplicate model_type labels within the same bucket
    # afterwards (e.g. two separate "GREAT NB" runs for TSP/EUC).
    raw_buckets: dict[tuple[str, str], list[tuple[str, list[float]]]] = defaultdict(
        list
    )

    for subfolder in MODEL_SUBFOLDERS:
        pattern = os.path.join(root, subfolder, "training_*.txt")
        for filepath in sorted(glob.glob(pattern)):
            with open(filepath, "r") as f:
                lines = f.readlines()

            header = parse_header(lines)
            problem = header.get("problem")
            distribution = header.get("data_distribution")

            if problem not in PROBLEMS or distribution not in DISTRIBUTIONS:
                # skips MIX runs, and anything with an unexpected/missing header
                continue

            try:
                losses = get_val_losses_from_lines(lines)
            except (IndexError, ValueError):
                print(f"  [skip] could not parse validation losses in {filepath}")
                continue

            if len(losses) < 5:
                # skips partial/aborted runs that barely started
                continue

            model_type = determine_model_type(header)

            # Normalize: the raw values are summed over the whole validation
            # set, not averaged. Divide to get a per-instance metric (avg.
            # tour length / route cost for TSP & CVRP, avg. collected prize
            # for OP).
            normalized_losses = [v / VALIDATION_SET_SIZE for v in losses]

            raw_buckets[(problem, distribution)].append((model_type, normalized_losses))

    # Disambiguate: if a bucket has more than one run of the same model
    # type, number them ("GREAT NB #1", "GREAT NB #2", ...) so every curve
    # still gets its own legend entry. If a model type is unique within its
    # bucket, leave its label as-is. `model_type` itself is kept unchanged
    # alongside the label so color assignment stays consistent.
    buckets: dict[tuple[str, str], list[tuple[str, str, list[float]]]] = defaultdict(
        list
    )
    for key, entries in raw_buckets.items():
        counts: dict[str, int] = defaultdict(int)
        for model_type, _ in entries:
            counts[model_type] += 1

        seen: dict[str, int] = defaultdict(int)
        for model_type, losses in entries:
            if counts[model_type] > 1:
                seen[model_type] += 1
                label = f"{model_type} #{seen[model_type]}"
            else:
                label = model_type
            buckets[key].append((label, model_type, losses))

    return buckets


def metric_label(problem: str) -> str:
    """Human-readable name for the per-instance metric, which differs for OP
    (a prize to maximize) vs. TSP/CVRP (a tour length / route cost to
    minimize).
    """
    if problem == "OP":
        return "Avg. Collected Prize per Instance"
    return (
        "Avg. Tour Length per Instance"
        if problem == "TSP"
        else "Avg. Route Cost per Instance"
    )


def plot_group(
    problem: str,
    distribution: str,
    runs: list[tuple[str, str, list[float]]],
    output_dir: str,
) -> Optional[str]:
    """Draw one overlay plot for all runs of a given (problem, distribution)
    and save it as a PNG. Returns the saved path, or None if there was
    nothing to plot.
    """
    if not runs:
        print(f"  [warn] no runs found for {problem} / {distribution}, skipping plot")
        return None

    ylabel = metric_label(problem)

    plt.figure(figsize=(10, 7))
    for legend_label, model_type, losses in runs:
        color = MODEL_COLORS.get(model_type, DEFAULT_COLOR)
        plt.plot(losses, label=legend_label, color=color, alpha=0.85)

    plt.title(f"Validation Performance — {problem} / {distribution}")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend(fontsize="small", loc="best")
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(
        output_dir, f"val_loss_summary_{problem}_{distribution}.png"
    )
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [saved] {out_path}  ({len(runs)} runs)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=FINAL_MODEL_PATH,
        help="Path to the final_models folder (default: FINAL_MODEL_PATH from great.utils.constants)",
    )
    parser.add_argument(
        "--output-dir",
        default="val_loss_summaries",
        help="Where to save the 9 summary PNGs (default: ./val_loss_summaries)",
    )
    args = parser.parse_args()

    print(f"Scanning {args.root} for training_*.txt files...")
    buckets = collect_runs(args.root)

    for problem in PROBLEMS:
        for distribution in DISTRIBUTIONS:
            runs = buckets.get((problem, distribution), [])
            plot_group(problem, distribution, runs, args.output_dir)


if __name__ == "__main__":
    main()
