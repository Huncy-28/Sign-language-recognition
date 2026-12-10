"""Prepare a three-category INCLUDE experiment manifest.

Reads the cleaned full INCLUDE manifest, filters Greetings, Pronouns, and
Animals, preserves the original train/val/test assignments, and writes a
new experiment manifest plus a JSON summary. It does not download or alter videos.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "metadata" / "include" / "cleaned" / "include.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "metadata" / "include" / "experiments"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

SELECTED_CATEGORIES = ["Greetings", "Pronouns", "Animals"]
REQUIRED_COLUMNS = {"parent_label", "label", "video_path", "source_split"}
VALID_SPLITS = {"train", "val", "test"}


def main() -> int:
    if not INPUT_CSV.exists():
        print(f"ERROR: Cleaned full manifest not found:\n{INPUT_CSV}")
        print("Run: python scripts/clean.py")
        return 1

    df = pd.read_csv(INPUT_CSV)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        print(f"ERROR: Manifest is missing required columns: {sorted(missing)}")
        print(f"Available columns: {list(df.columns)}")
        return 1

    # Normalize whitespace only; do not change label spelling or source paths.
    for col in ["parent_label", "label", "video_path", "source_split"]:
        df[col] = df[col].astype("string").str.strip()

    selected = df[df["parent_label"].isin(SELECTED_CATEGORIES)].copy()

    if selected.empty:
        print("ERROR: No rows found for the selected categories.")
        print("Categories expected:", SELECTED_CATEGORIES)
        print("Categories found:", sorted(df["parent_label"].dropna().unique().tolist()))
        return 1

    unknown_splits = sorted(set(selected["source_split"].dropna()) - VALID_SPLITS)
    if unknown_splits:
        print(f"ERROR: Unexpected split values: {unknown_splits}")
        return 1

    if selected[["parent_label", "label", "video_path", "source_split"]].isna().any().any():
        print("ERROR: Selected rows contain blank required fields. Resolve them before proceeding.")
        return 1

    # This source manifest is expected to have already quarantined conflicting paths.
    # Refuse to silently deduplicate any remaining repeated paths.
    duplicate_path_mask = selected["video_path"].duplicated(keep=False)
    if duplicate_path_mask.any():
        repeated = selected.loc[duplicate_path_mask, ["parent_label", "label", "video_path", "source_split"]]
        print("ERROR: Repeated video paths remain in the selected cleaned manifest:")
        print(repeated.to_string(index=False))
        return 1

    split_sets = {
        split: set(selected.loc[selected["source_split"] == split, "video_path"])
        for split in ["train", "val", "test"]
    }
    overlap = {
        "train_val": sorted(split_sets["train"] & split_sets["val"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "val_test": sorted(split_sets["val"] & split_sets["test"]),
    }
    if any(overlap.values()):
        print("ERROR: Video paths overlap across splits. Do not train on this manifest.")
        print({k: len(v) for k, v in overlap.items()})
        return 1

    # Stable ordering makes the generated manifest reproducible.
    selected = selected.sort_values(
        ["source_split", "parent_label", "label", "video_path"],
        kind="stable",
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / "selected.csv"
    summary_path = REPORT_DIR / "manifest_summary.json"
    class_counts_path = REPORT_DIR / "class_counts.csv"

    selected.to_csv(manifest_path, index=False)

    class_split = (
        selected.groupby(["parent_label", "label", "source_split"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
        .reset_index()
    )
    class_split["total"] = class_split[["train", "val", "test"]].sum(axis=1)
    class_split.to_csv(class_counts_path, index=False)

    category_counts = (
        selected.groupby("parent_label").agg(
            videos=("video_path", "nunique"),
            labels=("label", "nunique"),
        )
    )
    category_split_counts = (
        selected.groupby(["parent_label", "source_split"]).size().unstack(fill_value=0)
    )
    category_split_counts = category_split_counts.reindex(
        index=SELECTED_CATEGORIES, columns=["train", "val", "test"], fill_value=0
    )

    summary = {
        "dataset": "ai4bharat/INCLUDE",
        "benchmark": "Full INCLUDE only; INCLUDE-50 excluded",
        "selected_categories": SELECTED_CATEGORIES,
        "total_clean_video_paths": int(selected["video_path"].nunique()),
        "unique_labels": int(selected["label"].nunique()),
        "split_counts": {
            split: int((selected["source_split"] == split).sum())
            for split in ["train", "val", "test"]
        },
        "category_counts": {
            category: {
                "videos": int(category_counts.loc[category, "videos"]) if category in category_counts.index else 0,
                "labels": int(category_counts.loc[category, "labels"]) if category in category_counts.index else 0,
                "train": int(category_split_counts.loc[category, "train"]),
                "val": int(category_split_counts.loc[category, "val"]),
                "test": int(category_split_counts.loc[category, "test"]),
            }
            for category in SELECTED_CATEGORIES
        },
        "cross_split_path_overlap": {key: len(value) for key, value in overlap.items()},
        "duplicate_video_paths_remaining": int(selected["video_path"].duplicated().sum()),
        "video_files_checked": False,
        "note": "Metadata-only manifest. Archive contents and physical video existence have not yet been verified.",
        "outputs": {
            "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
            "class_split_counts": str(class_counts_path.relative_to(PROJECT_ROOT)),
            "summary": str(summary_path.relative_to(PROJECT_ROOT)),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== THREE-CATEGORY INCLUDE MANIFEST READY ===")
    print(json.dumps(summary, indent=2))
    print("\nClass-by-split counts:")
    print(class_split.to_string(index=False))
    print("\nNo videos were downloaded or extracted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
