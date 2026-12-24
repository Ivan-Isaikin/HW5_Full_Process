"""Task 0: simulate data drift in the current (production-like) feature distribution."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DATA = REPO_ROOT / "data" / "reference" / "reference_data.csv"
ORIGINAL_TEST_DATA = REPO_ROOT / "data" / "current" / "current_data_original.csv"
DRIFTED_DATA = REPO_ROOT / "data" / "current" / "current_data.csv"
DRIFT_PLOT = REPO_ROOT / "reports" / "drift_comparison.png"
TARGET_NAME = "target"
DEFAULT_FEATURES = ["feature_1", "feature_2"]
DEFAULT_SHIFT_STD = 1.5


def load_frames():
    if not ORIGINAL_TEST_DATA.exists():
        raise FileNotFoundError(
            f"{ORIGINAL_TEST_DATA} not found. Run scripts/train_model.py --mode baseline first."
        )
    # Always start from the untouched original test split so reruns never accumulate drift.
    original = pd.read_csv(ORIGINAL_TEST_DATA)
    reference = pd.read_csv(REFERENCE_DATA) if REFERENCE_DATA.exists() else None
    return reference, original


def apply_drift(frame, features, shift_std, direction):
    drifted = frame.copy()
    rows = []
    for name in features:
        before_mean = float(drifted[name].mean())
        before_std = float(drifted[name].std())
        shifted = before_mean + direction * shift_std * before_std
        # Keep the original spread: shift the whole column, do not rescale it.
        drifted[name] = drifted[name] - before_mean + shifted
        rows.append(
            {
                "feature": name,
                "mean_before": before_mean,
                "mean_after": float(drifted[name].mean()),
                "std_before": before_std,
                "std_after": float(drifted[name].std()),
                "shift_absolute": float(drifted[name].mean() - before_mean),
                "shift_in_std": direction * shift_std,
            }
        )
    return drifted, pd.DataFrame(rows)


def plot_comparison(reference, original, drifted, features, out_path, shift_std):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 4.5), squeeze=False)
    for ax, name in zip(axes[0], features):
        if reference is not None:
            ax.hist(
                reference[name],
                bins=40,
                density=True,
                histtype="step",
                linewidth=1.6,
                color="#555555",
                label="reference (train split)",
            )
        ax.hist(
            original[name],
            bins=40,
            density=True,
            histtype="step",
            linewidth=1.6,
            color="#1f77b4",
            label="current original",
        )
        ax.hist(
            drifted[name],
            bins=40,
            density=True,
            alpha=0.45,
            color="#d62728",
            label=f"current drifted (+{shift_std} std)",
        )
        ax.set_title(f"Distribution of {name}")
        ax.set_xlabel(name)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    fig.suptitle("Data drift simulation: reference vs current distributions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Simulate data drift in the current dataset.")
    parser.add_argument(
        "--features",
        nargs="+",
        default=DEFAULT_FEATURES,
        help="numeric features whose distribution should shift",
    )
    parser.add_argument(
        "--shift-std",
        type=float,
        default=DEFAULT_SHIFT_STD,
        help="drift strength in original standard deviations (default: 1.5)",
    )
    parser.add_argument(
        "--direction",
        type=float,
        default=1.0,
        choices=[-1.0, 1.0],
        help="sign of the mean shift",
    )
    parser.add_argument(
        "--output",
        default=str(DRIFTED_DATA),
        help="CSV for drifted data (must differ from the original test file)",
    )
    parser.add_argument(
        "--plot",
        default=str(DRIFT_PLOT),
        help="PNG with distribution comparison plots",
    )
    args = parser.parse_args()

    output = Path(args.output)
    plot_path = Path(args.plot)
    if output.resolve() == ORIGINAL_TEST_DATA.resolve():
        raise ValueError("Refusing to overwrite the original test split.")

    reference, original = load_frames()
    missing = [c for c in args.features if c not in original.columns]
    if missing:
        raise ValueError(f"Features not found in {ORIGINAL_TEST_DATA.name}: {missing}")

    drifted, table = apply_drift(original, args.features, args.shift_std, args.direction)

    if drifted[TARGET_NAME].equals(original[TARGET_NAME]):
        target_note = "unchanged"
    else:
        raise AssertionError("Target column must not be modified by drift simulation.")

    output.parent.mkdir(parents=True, exist_ok=True)
    drifted.to_csv(output, index=False, encoding="utf-8")
    plot_comparison(reference, original, drifted, args.features, plot_path, args.shift_std)

    pd.set_option("display.width", 160)
    print(f"[drift] source   : {ORIGINAL_TEST_DATA.relative_to(REPO_ROOT)} (rows={len(original)})")
    print(f"[drift] output   : {output}")
    print(f"[drift] plot     : {plot_path}")
    print(f"[drift] strength : {args.direction * args.shift_std} std")
    print(f"[drift] target   : {target_note}")
    print("[drift] stats before/after:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
