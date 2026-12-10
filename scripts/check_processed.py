import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/metadata/include/experiments/selected.csv"
PROCESSED = ROOT / "data/processed/processed.csv"
REPORT = ROOT / "outputs/reports/processed_check.json"

EXPECTED = {"train": 366, "val": 44, "test": 105}
EXPECTED_SHAPE = (32, 224, 224, 3)

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

source_rows = read_csv(SOURCE)
processed_rows = read_csv(PROCESSED)

source_map = {r["video_path"]: r for r in source_rows}
processed_map = {r["video_path"]: r for r in processed_rows}

errors = []

if len(source_rows) != 515:
    errors.append(f"Expected 515 source rows, found {len(source_rows)}")

if len(processed_rows) != 515:
    errors.append(f"Expected 515 processed rows, found {len(processed_rows)}")

if len(source_map) != len(source_rows):
    errors.append("Duplicate source video paths found")

if len(processed_map) != len(processed_rows):
    errors.append("Duplicate processed video paths found")

missing = sorted(set(source_map) - set(processed_map))
extra = sorted(set(processed_map) - set(source_map))

if missing:
    errors.append(f"{len(missing)} source videos missing from processed manifest")

if extra:
    errors.append(f"{len(extra)} unexpected processed videos found")

split_counts = Counter()
labels = set()
checked = 0

for video_path, row in processed_map.items():
    source = source_map.get(video_path)

    if source is None:
        continue

    if row["source_split"] != source["source_split"]:
        errors.append(f"Split mismatch: {video_path}")

    if row["label"] != source["label"]:
        errors.append(f"Label mismatch: {video_path}")

    if row["parent_label"] != source["parent_label"]:
        errors.append(f"Category mismatch: {video_path}")

    file_path = ROOT / row["processed_path"]

    if not file_path.is_file():
        errors.append(f"Processed file missing: {row['processed_path']}")
        continue

    try:
        with np.load(file_path, allow_pickle=False) as data:
            frames = data["frames"]

            if frames.shape != EXPECTED_SHAPE:
                errors.append(
                    f"Wrong shape for {video_path}: {frames.shape}"
                )

            if frames.dtype != np.uint8:
                errors.append(
                    f"Wrong data type for {video_path}: {frames.dtype}"
                )

            saved_split = str(data["source_split"].item())
            if saved_split != source["source_split"]:
                errors.append(f"Saved split mismatch: {video_path}")

        split_counts[row["source_split"]] += 1
        labels.add(row["label"])
        checked += 1

    except Exception as exc:
        errors.append(f"Cannot read {row['processed_path']}: {exc}")

summary = {
    "source_videos": len(source_rows),
    "processed_records": len(processed_rows),
    "processed_files_checked": checked,
    "split_counts": dict(split_counts),
    "unique_labels": len(labels),
    "expected_frame_shape": list(EXPECTED_SHAPE),
    "missing_videos": missing,
    "unexpected_videos": extra,
    "errors": errors,
    "status": "PASSED" if not errors and checked == 515 else "FAILED"
}

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("=== PROCESSED DATA VERIFICATION ===")
print(json.dumps(summary, indent=2))
print(f"\nReport saved: {REPORT}")

if summary["status"] != "PASSED":
    raise SystemExit(1)

print("\nSUCCESS: All 515 processed files passed verification.")
