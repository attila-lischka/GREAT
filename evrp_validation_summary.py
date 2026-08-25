"""
evrp_validation_summary.py

Sibling script to `summarize_validation_losses.py`, adapted for the EVRP
runs, which don't fit the TSP/CVRP/OP x EUC/XASY/TMAT grid:

  - Problem:      EVRP only (stored in the header as `problem >>> ECVRP`,
                   inside `final_models/EVRP/`)
  - Distribution: SF only
  - Model:        GREAT NB only, but trained twice -- once with
                   `augmentation_factor: 1` and once with
                   `augmentation_factor: 8`. Since there's no `matnet` /
                   `pointerformer` distinction to make here, the two runs are
                   told apart by their augmentation factor instead.

What this produces
-------------------
1. ONE combined overlay plot with both augmentation-factor runs on the same
   axes (`val_loss_summary_EVRP_SF.png`).
2. TWO individual plots, one per run (`val_loss_summary_EVRP_SF_aug1.png`,
   `val_loss_summary_EVRP_SF_aug8.png`).
3. ONE additional individual plot for the augmentation_factor=1 run with NO
   outlier filtering applied, i.e. the raw values
   (`val_loss_summary_EVRP_SF_aug1_unfiltered.png`) -- useful to see exactly
   how bad the spikes are and sanity-check that the filtered version above
   isn't hiding anything questionable.
4. ONE additional combined plot (both runs, filtered) that starts at epoch
   10 instead of epoch 0 (`val_loss_summary_EVRP_SF_from_epoch10.png`) --
   the first handful of epochs have by far the largest values on both runs,
   which compresses the more interesting later part of the curve into a
   thin band at the bottom of the y-axis.

All values are normalized to a per-instance metric exactly like the main
script (dividing by the hardcoded validation set size of 1000 -- see that
script's module docstring for the full explanation of why the raw
"Validation loss" numbers need this).

What unit is this actually in?
-------------------------------
Not kWh, and not a physical distance. In `great/dataset/dataset.py`,
`generate_data_ECVRP` loads edge weights from `node_travel_times.npz`, which
despite its name actually stores energy consumption in kWh for the fastest
real-world route between two sampled SF locations (computed via an
`EnergyEstimator` in `create_real_world_data.py`). In
`great/models/ecvrp_model.py`, those raw kWh edge weights are divided by the
instance's (randomly sampled) battery capacity in kWh
(`dists / battery_capas`) before being handed to the environment, so every
edge cost the environment/reward actually sees is a dimensionless
state-of-charge (SoC) fraction. `great/envs/ecvrp_env.py::_get_travel_distance`
sums these SoC fractions over the whole route (with a hard penalty if the
vehicle runs out of battery), and that per-instance sum is what "Validation
loss" tracks. So after normalization, the y-axis here is: **average energy
consumed per validation instance, expressed as a fraction of that
instance's battery capacity** -- e.g. a value of 5.0 means the route used
the equivalent of 5 full battery charges (including any recharging stops).

Outlier clipping
-----------------
The augmentation_factor=1 run has a handful of epochs where the validation
metric spikes to an enormous value (likely a numerically unstable decoding
rollout on a couple of validation batches), which -- left as-is -- would
blow out the y-axis and make the rest of the curve unreadable.

A *global* threshold (e.g. "cap anything above the 95th percentile") doesn't
work well here: validation loss declines steadily over training, so early
epochs are legitimately much higher than late epochs, and a global rule ends
up flagging perfectly normal early-training values as "outliers".

Instead, each curve is filtered with a Hampel filter: for every epoch, look
at a small window of neighboring epochs, compute their median and median
absolute deviation (MAD), and replace the epoch's value with the local
median only if it deviates from that local median by more than
`k * 1.4826 * MAD` (the 1.4826 factor makes MAD comparable to a standard
deviation for roughly-normal noise) *and* by more than a minimum relative
deviation (default 10% of the local median) -- the second condition stops
tiny, ordinary noise in flat/converged regions (where MAD is naturally
small) from being flagged as an "outlier". Because the comparison is local,
a smoothly declining curve is untouched, while an isolated spike -- which
looks nothing like its immediate neighbors -- gets pulled back down to the
local trend. In practice, well-behaved curves (like augmentation_factor=8
here) have no genuine spikes, so the filter is a no-op for them.

Usage
-----
    python evrp_validation_summary.py

Optionally override the folder that is searched for `training_*.txt` files
(defaults to `great.utils.constants.FINAL_MODEL_PATH`) via --root, the
output directory via --output-dir, and the clipping strength via --clip-k:

    python evrp_validation_summary.py --root /path/to/final_models --clip-k 3.0
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np

# Bigger fonts across all plots (title, axis labels, tick labels, legend),
# matching summarize_validation_losses.py.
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
    FINAL_MODEL_PATH = "final_models"

# The header stores the problem as "ECVRP", but we display it as "EVRP"
# (matching the final_models/EVRP/ folder name) everywhere else.
HEADER_PROBLEM_VALUE = "ECVRP"
PROBLEM_DISPLAY_NAME = "EVRP"
DISTRIBUTION = "SF"

# training txt files live directly under this subfolder of final_models
MODEL_SUBFOLDER = "EVRP"

# Fixed colors per augmentation factor so a given run type is always drawn
# the same color, in both the combined and the individual plots.
AUG_FACTOR_COLORS = {
    "1": "tab:blue",
    "8": "tab:orange",
}
DEFAULT_COLOR = "tab:gray"  # fallback for any unexpected augmentation factor

# Validation datasets are hardcoded to this many instances in
# great/utils/utils.py:get_valdataset (dataset_size=1000), independent of
# the training dataset_size in the run's config/header. The raw "Validation
# loss" values are the SUM over this many instances, so dividing by it gives
# the average route cost per instance.
VALIDATION_SET_SIZE = 1000


def parse_header(lines: list[str]) -> dict[str, str]:
    """Parse the `key >>> value` header lines into a dict."""
    header = {}
    for line in lines:
        if ">>>" in line:
            key, _, value = line.partition(">>>")
            header[key.strip()] = value.strip()
    return header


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


def clip_outliers(
    values: list[float],
    window: int = 7,
    k: float = 3.0,
    min_relative_deviation: float = 0.1,
) -> tuple[list[float], int]:
    """Hampel filter: replace values that deviate from their *local*
    (windowed) median by more than `k * 1.4826 * local_MAD` with that local
    median. Returns (filtered_values, num_points_flagged).

    Unlike a global threshold, this only reacts to points that look
    anomalous relative to their immediate neighbors, so a steadily
    declining/rising training curve is left untouched while isolated spikes
    get pulled back down to the local trend.

    In flat/converged regions the local MAD can be tiny, which would make
    the pure MAD-based threshold flag completely normal single-digit noise
    as an "outlier". To avoid that, the effective threshold is also floored
    at `min_relative_deviation` (fraction) of the local median, so a point
    only gets flagged if it's both a local MAD outlier AND a meaningfully
    large jump in absolute terms (default: at least 10% away from its
    neighborhood).
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    half = window // 2
    filtered = arr.copy()
    num_flagged = 0

    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        local = arr[lo:hi]
        med = np.median(local)
        mad = np.median(np.abs(local - med))

        threshold = max(k * 1.4826 * mad, min_relative_deviation * abs(med))

        if threshold > 0 and abs(arr[i] - med) > threshold:
            filtered[i] = med
            num_flagged += 1

    return filtered.tolist(), num_flagged


def collect_runs(root: str) -> list[tuple[str, str, list[float]]]:
    """Walk final_models/EVRP/ and collect every training_*.txt run whose
    header matches problem=ECVRP, distribution=SF.

    Returns: [(legend_label, augmentation_factor, normalized_loss_list), ...]
    """
    runs: list[tuple[str, str, list[float]]] = []

    pattern = os.path.join(root, MODEL_SUBFOLDER, "training_*.txt")
    for filepath in sorted(glob.glob(pattern)):
        with open(filepath, "r") as f:
            lines = f.readlines()

        header = parse_header(lines)
        problem = header.get("problem")
        distribution = header.get("data_distribution")

        if problem != HEADER_PROBLEM_VALUE or distribution != DISTRIBUTION:
            continue

        try:
            losses = get_val_losses_from_lines(lines)
        except (IndexError, ValueError):
            print(f"  [skip] could not parse validation losses in {filepath}")
            continue

        if len(losses) < 5:
            # skips partial/aborted runs that barely started
            continue

        aug_factor = header.get("augmentation_factor", "?")

        # Normalize to average route cost per instance (see module docstring).
        normalized_losses = [v / VALIDATION_SET_SIZE for v in losses]

        label = f"GREAT NB (aug factor {aug_factor})"
        runs.append((label, aug_factor, normalized_losses))

    return runs


def plot_curves(
    entries: list[tuple[str, str, list[float]]],
    title: str,
    out_path: str,
    clip_window: int,
    clip_k: float,
    apply_filter: bool = True,
    start_epoch: int = 0,
) -> None:
    """Draw the given (label, aug_factor, losses) entries on one figure and
    save it.

    apply_filter: if True (default), each curve is independently smoothed
        via `clip_outliers` (Hampel filter) before plotting. If False, the
        raw values are plotted as-is.
    start_epoch: if > 0, only epochs >= start_epoch are plotted, with the
        x-axis still showing the true epoch number (not reset to 0).
    """
    plt.figure(figsize=(11, 7))
    for label, aug_factor, losses in entries:
        color = AUG_FACTOR_COLORS.get(aug_factor, DEFAULT_COLOR)

        if apply_filter:
            plot_values, num_flagged = clip_outliers(
                losses, window=clip_window, k=clip_k
            )
            if num_flagged:
                print(f"    [clip] {label}: smoothed {num_flagged} outlier epoch(s)")
        else:
            plot_values = losses

        epochs = list(range(len(plot_values)))
        if start_epoch > 0:
            epochs = epochs[start_epoch:]
            plot_values = plot_values[start_epoch:]

        plt.plot(epochs, plot_values, label=label, color=color, alpha=0.85)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Avg. Battery Capacity Consumed\nper Instance (× full charges)")
    plt.legend(fontsize="small", loc="best")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [saved] {out_path}")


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
        help="Where to save the summary PNGs (default: ./val_loss_summaries)",
    )
    parser.add_argument(
        "--clip-window",
        type=int,
        default=7,
        help="Window size (in epochs) used by the Hampel filter for outlier smoothing (default: 7)",
    )
    parser.add_argument(
        "--clip-k",
        type=float,
        default=3.0,
        help="Hampel filter threshold in local-MAD units; higher = less aggressive (default: 3.0)",
    )
    args = parser.parse_args()

    print(f"Scanning {args.root}/{MODEL_SUBFOLDER} for training_*.txt files...")
    runs = collect_runs(args.root)

    if not runs:
        print(
            f"  [warn] no {PROBLEM_DISPLAY_NAME}/{DISTRIBUTION} runs found, nothing to plot"
        )
        return

    # 1) combined plot with both augmentation-factor runs overlaid
    combined_path = os.path.join(
        args.output_dir, f"val_loss_summary_{PROBLEM_DISPLAY_NAME}_{DISTRIBUTION}.png"
    )
    plot_curves(
        runs,
        title=f"Validation Performance — {PROBLEM_DISPLAY_NAME} / {DISTRIBUTION}",
        out_path=combined_path,
        clip_window=args.clip_window,
        clip_k=args.clip_k,
    )

    # 2) one individual plot per run
    for label, aug_factor, losses in runs:
        individual_path = os.path.join(
            args.output_dir,
            f"val_loss_summary_{PROBLEM_DISPLAY_NAME}_{DISTRIBUTION}_aug{aug_factor}.png",
        )
        plot_curves(
            [(label, aug_factor, losses)],
            title=f"Validation Performance — {PROBLEM_DISPLAY_NAME} / {DISTRIBUTION}",
            out_path=individual_path,
            clip_window=args.clip_window,
            clip_k=args.clip_k,
        )

    # 3) aug_factor=1 run, unfiltered (raw values, no Hampel smoothing) --
    # useful to see exactly how bad the spikes are before filtering.
    aug1_runs = [r for r in runs if r[1] == "1"]
    for label, aug_factor, losses in aug1_runs:
        unfiltered_path = os.path.join(
            args.output_dir,
            f"val_loss_summary_{PROBLEM_DISPLAY_NAME}_{DISTRIBUTION}_aug{aug_factor}_unfiltered.png",
        )
        plot_curves(
            [(label, aug_factor, losses)],
            title=f"Validation Performance (unfiltered) — {PROBLEM_DISPLAY_NAME} / {DISTRIBUTION}",
            out_path=unfiltered_path,
            clip_window=args.clip_window,
            clip_k=args.clip_k,
            apply_filter=False,
        )

    # 4) combined plot (both runs, filtered), starting at epoch 10 instead
    # of 0, so the large early-training values don't compress the more
    # interesting later part of the curve.
    from_epoch10_path = os.path.join(
        args.output_dir,
        f"val_loss_summary_{PROBLEM_DISPLAY_NAME}_{DISTRIBUTION}_from_epoch10.png",
    )
    plot_curves(
        runs,
        title=f"Validation Performance (from epoch 10) — {PROBLEM_DISPLAY_NAME} / {DISTRIBUTION}",
        out_path=from_epoch10_path,
        clip_window=args.clip_window,
        clip_k=args.clip_k,
        start_epoch=10,
    )


if __name__ == "__main__":
    main()
