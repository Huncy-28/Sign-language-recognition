#!/usr/bin/env python3
"""Decode one video and uniformly sample RGB frames."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "data" / "metadata" / "include"
    / "experiments" / "selected.csv"
)

VIDEO_ROOT = ROOT / "data" / "raw" / "include_videos"
OUTPUT_DIR = ROOT / "outputs" / "preview"

VALID_SPLITS = {"train", "val", "test"}


def letterbox_rgb(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """Convert BGR to RGB, resize without distortion and pad."""

    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    height, width = frame.shape[:2]
    scale = min(size / width, size / height)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    x = (size - new_width) // 2
    y = (size - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas


def read_first_record() -> dict:
    """Read and validate the first manifest record."""

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    with MANIFEST.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "video_path",
            "label",
            "parent_label",
            "source_split",
        }

        if not reader.fieldnames:
            raise ValueError("Manifest has no column headers.")

        missing = required_columns - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Manifest is missing required columns: {sorted(missing)}"
            )

        row = next(reader, None)

    if row is None:
        raise ValueError("Manifest contains no video records.")

    split = row["source_split"].strip().lower()

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid source_split: {split!r}. "
            f"Expected one of {sorted(VALID_SPLITS)}."
        )

    row["source_split"] = split

    return row


def decode_video(video_path: Path) -> tuple[int, float, int]:
    """Decode the complete video and return frame count and metadata."""

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    decoded_count = 0

    while True:
        success, _ = capture.read()

        if not success:
            break

        decoded_count += 1

    capture.release()

    if decoded_count == 0:
        raise RuntimeError(f"No frames decoded from: {video_path}")

    return decoded_count, fps, reported_frames


def sample_video(
    video_path: Path,
    decoded_count: int,
    frame_count: int,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample frames uniformly across the complete video."""

    indices = np.rint(
        np.linspace(0, decoded_count - 1, frame_count)
    ).astype(int)

    wanted = set(int(index) for index in indices)
    sampled_frames = {}

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not reopen video: {video_path}")

    frame_index = 0

    while True:
        success, frame = capture.read()

        if not success:
            break

        if frame_index in wanted:
            sampled_frames[frame_index] = letterbox_rgb(frame, size)

        frame_index += 1

    capture.release()

    missing = wanted - sampled_frames.keys()

    if missing:
        raise RuntimeError(
            f"Could not retrieve sampled frames: {sorted(missing)}"
        )

    sampled = np.stack(
        [sampled_frames[int(index)] for index in indices]
    )

    return sampled, indices


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample frames from one sign-language video."
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=32,
        help="Number of frames to sample (default: 32).",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Square output image size (default: 224).",
    )

    args = parser.parse_args()

    if args.frames < 1 or args.size < 1:
        parser.error("--frames and --size must be positive integers.")

    # Read metadata.
    row = read_first_record()

    relative_path = Path(
        row["video_path"].replace("\\", "/")
    )

    video_path = VIDEO_ROOT / relative_path

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    # Decode the complete video.
    decoded_count, fps, reported_frames = decode_video(video_path)

    # Sample frames.
    sampled, indices = sample_video(
        video_path=video_path,
        decoded_count=decoded_count,
        frame_count=args.frames,
        size=args.size,
    )

    # Prepare output directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    archive_path = OUTPUT_DIR / "sampled_frames.npz"

    # Save frames and metadata.
    np.savez_compressed(
        archive_path,
        frames=sampled,
        video_path=str(relative_path).replace("\\", "/"),
        label=row["label"],
        parent_label=row["parent_label"],
        split=row["source_split"],
        fps=fps,
        decoded_frame_count=decoded_count,
        reported_frame_count=reported_frames,
        sampled_indices=indices,
    )

    # Create contact sheet.
    columns = 4
    rows = int(np.ceil(args.frames / columns))

    sheet = np.zeros(
        (rows * args.size, columns * args.size, 3),
        dtype=np.uint8,
    )

    for i, rgb_frame in enumerate(sampled):
        r, c = divmod(i, columns)

        bgr_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR,
        )

        sheet[
            r * args.size:(r + 1) * args.size,
            c * args.size:(c + 1) * args.size,
        ] = bgr_frame

    sheet_path = OUTPUT_DIR / "sampled_frames.jpg"

    if not cv2.imwrite(str(sheet_path), sheet):
        raise RuntimeError("Could not save contact sheet.")

    # Create summary.
    summary = {
        "video_path": str(relative_path).replace("\\", "/"),
        "label": row["label"],
        "parent_label": row["parent_label"],

        # Both outputs use the correct manifest column.
        "split": row["source_split"],

        "fps": fps,
        "reported_frame_count": reported_frames,
        "fully_decoded_frames": decoded_count,
        "sampled_frames": int(sampled.shape[0]),
        "sample_shape_nhwc": list(sampled.shape),
        "aspect_ratio_preserved": True,
        "outputs": [
            str(archive_path),
            str(sheet_path),
        ],
    }

    summary_path = OUTPUT_DIR / "sampling_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("=== ONE-VIDEO FULL DECODE AND FRAME SAMPLING ===")
    print(json.dumps(summary, indent=2))

    print("\nInspect the contact sheet before processing all videos.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)