
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# Resolve project root independently of the terminal's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = PROJECT_ROOT / "outputs" / "reports" / "records.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "metadata" / "include" / "cleaned"

REQUIRED_COLUMNS = {
    "parent_label",
    "label",
    "video_path",
    "include_50",
    "source_split",
}


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value

    value_text = str(value).strip().lower()

    if value_text in {"true", "1", "yes", "y"}:
        return True

    if value_text in {"false", "0", "no", "n"}:
        return False

    raise ValueError(f"Unrecognized include_50 value: {value!r}")


def clean_benchmark(
    df: pd.DataFrame,
    include_50: bool,
    benchmark_name: str,
):
    subset = df.loc[df["include_50"] == include_50].copy()

    # Quarantine every path with conflicting labels.
    labels_per_path = subset.groupby("video_path")["label"].nunique(
        dropna=False
    )
    conflicting_paths = set(
        labels_per_path[labels_per_path > 1].index
    )

    conflicts = subset.loc[
        subset["video_path"].isin(conflicting_paths)
    ].copy()

    if not conflicts.empty:
        conflicts.insert(0, "benchmark", benchmark_name)

    usable = subset.loc[
        ~subset["video_path"].isin(conflicting_paths)
    ].copy()

    # Remove exact duplicate metadata records.
    rows_before_deduplication = len(usable)

    usable = usable.drop_duplicates(
        subset=[
            "parent_label",
            "label",
            "video_path",
            "include_50",
            "source_split",
        ]
    ).copy()

    exact_duplicates_removed = (
        rows_before_deduplication - len(usable)
    )

    # Validate remaining video paths.
    if usable.groupby("video_path")["label"].nunique(
        dropna=False
    ).gt(1).any():
        raise AssertionError(
            f"{benchmark_name}: conflicting labels remain"
        )

    if usable.groupby("video_path")["source_split"].nunique(
        dropna=False
    ).gt(1).any():
        raise AssertionError(
            f"{benchmark_name}: a video path occurs in multiple splits"
        )

    if usable["video_path"].duplicated().any():
        raise AssertionError(
            f"{benchmark_name}: duplicate video paths remain after cleaning"
        )

    split_counts = (
        usable.groupby("source_split")["video_path"]
        .nunique()
        .sort_index()
        .to_dict()
    )

    summary = {
        "benchmark": benchmark_name,
        "original_rows": int(len(subset)),
        "original_unique_video_paths": int(
            subset["video_path"].nunique()
        ),
        "conflicting_video_paths_quarantined": int(
            len(conflicting_paths)
        ),
        "metadata_rows_quarantined": int(len(conflicts)),
        "exact_duplicate_rows_removed_after_quarantine": int(
            exact_duplicates_removed
        ),
        "clean_rows": int(len(usable)),
        "clean_unique_video_paths": int(
            usable["video_path"].nunique()
        ),
        "clean_split_counts": {
            k: int(v) for k, v in split_counts.items()
        },
        "cross_split_video_path_overlap": 0,
    }

    return usable, conflicts, summary


def main() -> None:
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Cannot find {INPUT_CSV}. "
            "Run scripts/audit.py first to generate the metadata CSV."
        )

    df = pd.read_csv(INPUT_CSV)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Metadata CSV is missing required columns: {sorted(missing)}"
        )

    df["include_50"] = df["include_50"].map(parse_bool)

    df["video_path"] = (
        df["video_path"].fillna("").astype(str).str.strip()
    )
    df["label"] = (
        df["label"].fillna("").astype(str).str.strip()
    )

    if (df["video_path"] == "").any() or (df["label"] == "").any():
        raise ValueError(
            "Blank video_path or label values found. "
            "Inspect the raw metadata before cleaning."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    full_clean, full_conflicts, full_summary = clean_benchmark(
        df, False, "INCLUDE"
    )

    subset_clean, subset_conflicts, subset_summary = clean_benchmark(
        df, True, "INCLUDE-50"
    )

    full_path = OUTPUT_DIR / "include.csv"
    subset_path = OUTPUT_DIR / "include50.csv"
    conflicts_path = OUTPUT_DIR / "conflicts.csv"
    summary_path = OUTPUT_DIR / "clean_summary.json"

    full_clean.to_csv(full_path, index=False)
    subset_clean.to_csv(subset_path, index=False)

    all_conflicts = pd.concat(
        [full_conflicts, subset_conflicts],
        ignore_index=True,
    )

    all_conflicts.to_csv(conflicts_path, index=False)

    full_paths = set(full_clean["video_path"])
    subset_paths = set(subset_clean["video_path"])

    summary = {
        "source": str(INPUT_CSV.relative_to(PROJECT_ROOT)),
        "policy": (
            "Quarantine every path with multiple labels within its own "
            "benchmark; deduplicate exact records; preserve original "
            "source metadata."
        ),
        "include_full": full_summary,
        "include_50": subset_summary,
        "clean_video_paths_shared_between_benchmarks": int(
            len(full_paths & subset_paths)
        ),
        "warning": (
            "INCLUDE-50 is a subset of INCLUDE, not an independent dataset. "
            "Do not combine the manifests or train on one and test on the "
            "other as if they were independent."
        ),
        "outputs": {
            "include_full_manifest": str(
                full_path.relative_to(PROJECT_ROOT)
            ),
            "include_50_manifest": str(
                subset_path.relative_to(PROJECT_ROOT)
            ),
            "conflicts_quarantined": str(
                conflicts_path.relative_to(PROJECT_ROOT)
            ),
        },
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== INCLUDE CLEANING COMPLETE ===")
    print(json.dumps(summary, indent=2))
    print("\nOriginal audit CSV was not modified.")


if __name__ == "__main__":
    main()
