
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fusion"
OUTPUT = RESULTS / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
]

SEED = 42
N_BOOTSTRAP = 10000


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(SEED)

    indices = rng.integers(
        0,
        len(values),
        size=(N_BOOTSTRAP, len(values))
    )

    means = values[indices].mean(axis=1)

    return tuple(
        np.percentile(means, [2.5, 97.5])
    )


def load_results(variant, metadata):
    visual = pd.read_csv(
        RESULTS / "visual_baseline"
        / variant / "per_image.csv"
    )

    mixed = pd.read_csv(
        RESULTS / "best_mixed"
        / variant / "per_image.csv"
    )

    visual = visual[visual["label"] == 1]
    mixed = mixed[mixed["label"] == 1]

    df = visual[
        ["base_id", "iou", "f1"]
    ].merge(
        mixed[["base_id", "iou", "f1"]],
        on="base_id",
        suffixes=("_visual", "_mixed"),
        validate="one_to_one"
    )

    assert len(df) == len(visual) == len(mixed)

    df = df.merge(
        metadata,
        on="base_id",
        how="left",
        validate="one_to_one"
    )

    assert df["edit_area"].notna().all()
    assert len(df) == 99

    df["variant"] = variant

    df["delta_iou"] = (
        df["iou_mixed"] - df["iou_visual"]
    )

    df["delta_f1"] = (
        df["f1_mixed"] - df["f1_visual"]
    )

    df["area_group"] = pd.cut(
        df["edit_area"],
        bins=[0, 0.05, 0.15, 1.0],
        labels=[
            "Small (<5%)",
            "Medium (5-15%)",
            "Large (>=15%)"
        ],
        right=False,
        include_lowest=True
    )

    assert df["area_group"].notna().all()

    return df


def summarize(df, variant, group):
    low, high = bootstrap_ci(
        df["delta_iou"].values
    )

    visual_iou = df["iou_visual"].mean()
    mixed_iou = df["iou_mixed"].mean()

    return {
        "variant": variant,
        "group": group,
        "n": len(df),
        "visual_iou": visual_iou,
        "mixed_iou": mixed_iou,
        "delta_iou": df["delta_iou"].mean(),
        "relative_change_percent": (
            100 * (mixed_iou - visual_iou)
            / max(visual_iou, 1e-8)
        ),
        "ci95_low": low,
        "ci95_high": high,
        "visual_f1": df["f1_visual"].mean(),
        "mixed_f1": df["f1_mixed"].mean(),
        "improved_fraction": (
            df["delta_iou"] > 0
        ).mean(),
        "ci_excludes_zero": bool(
            low > 0 or high < 0
        )
    }


def main():
    metadata = pd.read_csv(
        ROOT / "data" / "dataset" / "metadata.csv"
    )

    metadata = metadata[
        metadata["split"] == "test"
    ][
        [
            "base_id",
            "edit_area",
            "generator",
            "mask_strategy"
        ]
    ]

    all_data = []
    summary = []

    for variant in VARIANTS:
        df = load_results(variant, metadata)

        all_data.append(df)

        summary.append(
            summarize(df, variant, "All")
        )

        for group, part in df.groupby(
            "area_group",
            observed=True
        ):
            summary.append(
                summarize(
                    part,
                    variant,
                    str(group)
                )
            )

    full = pd.concat(
        all_data,
        ignore_index=True
    )

    result = pd.DataFrame(summary)

    full.to_csv(
        OUTPUT / "per_image_analysis.csv",
        index=False
    )

    result.to_csv(
        OUTPUT / "area_comparison.csv",
        index=False
    )

    result.to_json(
        OUTPUT / "area_comparison.json",
        orient="records",
        indent=2
    )

    original = result[
        (result["variant"] == "original")
        & (result["group"] != "All")
    ]

    x = np.arange(len(original))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        original["visual_iou"],
        width,
        label="CLIP"
    )

    ax.bar(
        x + width / 2,
        original["mixed_iou"],
        width,
        label="CLIP + Cross-modal"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(original["group"])
    ax.set_ylabel("Mean IoU")
    ax.set_title("Localization by edit area")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "iou_by_area.png",
        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    overall = result[
        result["group"] == "All"
    ]

    x = np.arange(len(overall))

    delta = overall["delta_iou"].to_numpy()

    errors = np.vstack([
        delta - overall["ci95_low"].to_numpy(),
        overall["ci95_high"].to_numpy() - delta
    ])

    ax.errorbar(
        x,
        delta,
        yerr=errors,
        fmt="o",
        capsize=5
    )

    ax.axhline(
        0,
        linestyle="--",
        color="gray"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        overall["variant"],
        rotation=15
    )

    ax.set_ylabel("IoU difference")
    ax.set_title(
        "Fusion effect with 95% bootstrap CI"
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "bootstrap_ci.png",
        dpi=300
    )

    plt.close(fig)

    print(
        result.round(5).to_string(index=False)
    )

    print("\nFUSION ANALYSIS COMPLETE")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
