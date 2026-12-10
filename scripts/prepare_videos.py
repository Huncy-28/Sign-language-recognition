#!/usr/bin/env python3
"""Prepare sampled video frames for the INCLUDE dataset."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "data/metadata/include/experiments/selected.csv"
VIDEO_ROOT = ROOT / "data/raw/include_videos"
OUTPUT_ROOT = ROOT / "data/processed/frames"

REPORTS = ROOT / "outputs/reports"
PROCESSED_LIST = ROOT / "data/processed/processed.csv"
ERROR_LIST = REPORTS / "processing_errors.csv"
SUMMARY_FILE = REPORTS / "processing_summary.json"

FRAME_COUNT = 32
IMAGE_SIZE = 224

VALID_SPLITS = {"train", "val", "test"}

REQUIRED_COLUMNS = {
    "video_path",
    "label",
    "parent_label",
    "source_split",
}


def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Manifest has no headers.")

        missing = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        records = list(reader)

    if len(records) != 515:
        raise ValueError(
            f"Expected 515 manifest records, found {len(records)}."
        )

    seen = set()

    for row in records:
        path = row["video_path"].strip().replace("\\", "/")

        if not path or path.startswith("/") or ".." in Path(path).parts:
            raise ValueError(f"Unsafe video path: {path}")

        if path in seen:
            raise ValueError(f"Duplicate video path: {path}")

        seen.add(path)
        row["video_path"] = path
        row["source_split"] = row["source_split"].strip().lower()

        if row["source_split"] not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {row['source_split']}")

        if not row["label"].strip() or not row["parent_label"].strip():
            raise ValueError(f"Missing label: {path}")

    return records


def resize_frame(frame):
    """Convert BGR to RGB and resize without distorting proportions."""

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    height, width = rgb.shape[:2]
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cv2.resize(
        rgb,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8,
    )

    x = (IMAGE_SIZE - new_width) // 2
    y = (IMAGE_SIZE - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas


def count_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError("Cannot open video.")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    count = 0

    while True:
        success, _ = capture.read()

        if not success:
            break

        count += 1

    capture.release()

    if count == 0:
        raise RuntimeError("No frames could be decoded.")

    return count, fps, reported_count


def sample_frames(video_path, decoded_count):
    indices = np.rint(
        np.linspace(0, decoded_count - 1, FRAME_COUNT)
    ).astype(int)

    required = set(int(i) for i in indices)
    sampled = {}

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError("Cannot reopen video.")

    index = 0

    while True:
        success, frame = capture.read()

        if not success:
            break

        if index in required:
            sampled[index] = resize_frame(frame)

        index += 1

    capture.release()

    missing = required - sampled.keys()

    if missing:
        raise RuntimeError(f"Missing sampled frames: {sorted(missing)}")

    frames = np.stack([sampled[int(i)] for i in indices])

    return frames, indices


def save_video(output_path, frames, row, fps, decoded, reported, indices):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file so interrupted writes aren't mistaken
    # for completed processed videos.
    temporary = output_path.with_name(output_path.name + ".tmp")

    try:
        with temporary.open("wb") as file:
            np.savez_compressed(
                file,
                frames=frames,
                video_path=row["video_path"],
                label=row["label"],
                parent_label=row["parent_label"],
                source_split=row["source_split"],
                fps=fps,
                decoded_frame_count=decoded,
                reported_frame_count=reported,
                sampled_indices=indices,
            )

        temporary.replace(output_path)

    finally:
        if temporary.exists():
            temporary.unlink()


def write_csv(path, records, columns):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    records = load_manifest()

    print("=== PREPARING ALL INCLUDE VIDEOS ===")
    print(f"Videos: {len(records)}")
    print(f"Frames per video: {FRAME_COUNT}")
    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")

    split_counts = {
        split: sum(r["source_split"] == split for r in records)
        for split in sorted(VALID_SPLITS)
    }

    print("Original splits:", split_counts)

    processed = []
    errors = []

    for number, row in enumerate(records, start=1):
        relative = Path(*row["video_path"].split("/"))
        video_path = VIDEO_ROOT / relative

        output_path = (
            OUTPUT_ROOT
            / row["source_split"]
            / relative.with_suffix(".npz")
        )

        try:
            if not video_path.is_file():
                raise FileNotFoundError(f"Video missing: {video_path}")

            decoded, fps, reported = count_frames(video_path)

            frames, indices = sample_frames(video_path, decoded)

            save_video(
                output_path,
                frames,
                row,
                fps,
                decoded,
                reported,
                indices,
            )

            processed.append({
                "video_path": row["video_path"],
                "processed_path": output_path.relative_to(ROOT).as_posix(),
                "label": row["label"],
                "parent_label": row["parent_label"],
                "source_split": row["source_split"],
                "decoded_frames": decoded,
                "sampled_frames": FRAME_COUNT,
            })

        except Exception as exc:
            errors.append({
                "video_path": row["video_path"],
                "source_split": row["source_split"],
                "error": f"{type(exc).__name__}: {exc}",
            })

        if number % 10 == 0 or number == len(records):
            print(
                f"{number}/{len(records)} | "
                f"Success: {len(processed)} | "
                f"Errors: {len(errors)}"
            )

    columns = [
        "video_path",
        "processed_path",
        "label",
        "parent_label",
        "source_split",
        "decoded_frames",
        "sampled_frames",
    ]

    write_csv(PROCESSED_LIST, processed, columns)

    write_csv(
        ERROR_LIST,
        errors,
        ["video_path", "source_split", "error"],
    )

    summary = {
        "dataset": "INCLUDE",
        "manifest_records": len(records),
        "videos_processed": len(processed),
        "videos_failed": len(errors),
        "original_split_counts": split_counts,
        "processed_split_counts": {
            split: sum(
                r["source_split"] == split for r in processed
            )
            for split in sorted(VALID_SPLITS)
        },
        "frames_per_video": FRAME_COUNT,
        "image_size": IMAGE_SIZE,
        "frame_shape": [FRAME_COUNT, IMAGE_SIZE, IMAGE_SIZE, 3],
        "format": "NPZ",
        "processed_manifest": str(PROCESSED_LIST.relative_to(ROOT)),
        "error_report": str(ERROR_LIST.relative_to(ROOT)),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== PROCESSING SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if errors:
        print("\nSome videos failed. Inspect processing_errors.csv.")
        return 1

    print("\nSUCCESS: All videos processed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
