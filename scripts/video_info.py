#!/usr/bin/env python3
"""Inspect video properties for the cleaned INCLUDE experiment manifest.

Run from the project root:
    python scripts/video_info.py

This script does not modify, move, or delete videos.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

try:
    import cv2
    import pandas as pd
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    print("Install the required packages in the active virtual environment:")
    print("  python -m pip install opencv-python pandas")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "metadata" / "include" / "experiments" / "selected.csv"
VIDEO_ROOT = ROOT / "data" / "raw" / "include_videos"
REPORT_DIR = ROOT / "outputs" / "reports"
CSV_REPORT = REPORT_DIR / "video_stats.csv"
JSON_REPORT = REPORT_DIR / "video_summary.json"

VIDEO_COLUMN = "video_path"


def safe_int(value: float) -> int | None:
    return int(value) if value and value > 0 else None


def inspect_video(relative_path: str) -> dict[str, Any]:
    # Archive paths use forward slashes; Path handles them on Windows as well.
    clean_relative = relative_path.replace("\\", "/").lstrip("/")
    video_path = (VIDEO_ROOT / Path(clean_relative)).resolve()

    result: dict[str, Any] = {
        "video_path": clean_relative,
        "exists": video_path.is_file(),
        "readable": False,
        "width": None,
        "height": None,
        "fps": None,
        "frame_count": None,
        "duration_seconds": None,
        "sample_frames_read": 0,
        "issue": "",
    }

    # Prevent a manifest path from escaping the extraction directory.
    try:
        video_path.relative_to(VIDEO_ROOT.resolve())
    except ValueError:
        result["issue"] = "unsafe_path_outside_video_root"
        return result

    if not result["exists"]:
        result["issue"] = "file_not_found"
        return result

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        result["issue"] = "opencv_cannot_open_video"
        capture.release()
        return result

    width = safe_int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = safe_int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_value = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps_value if fps_value > 0 else None
    frame_count = safe_int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    result["width"] = width
    result["height"] = height
    result["fps"] = round(fps, 4) if fps is not None else None
    result["frame_count"] = frame_count
    result["duration_seconds"] = round(frame_count / fps, 3) if frame_count and fps else None

    # Probe start, middle and near-end frames. This checks more than just the header.
    if frame_count:
        indices = sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)})
    else:
        indices = [0]

    readable_count = 0
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok and frame is not None and frame.size > 0:
            readable_count += 1

    capture.release()
    result["sample_frames_read"] = readable_count
    result["readable"] = readable_count == len(indices) and width is not None and height is not None

    if not result["readable"]:
        result["issue"] = "one_or_more_frame_probes_failed_or_missing_properties"
    elif fps is None or frame_count is None:
        result["issue"] = "missing_fps_or_frame_count_metadata"

    return result


def main() -> None:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")
    if not VIDEO_ROOT.is_dir():
        raise FileNotFoundError(f"Video extraction folder not found: {VIDEO_ROOT}")

    manifest = pd.read_csv(MANIFEST)
    if VIDEO_COLUMN not in manifest.columns:
        raise ValueError(
            f"Expected column '{VIDEO_COLUMN}' in manifest. Found: {list(manifest.columns)}"
        )

    paths = manifest[VIDEO_COLUMN].dropna().astype(str).drop_duplicates().tolist()
    print("=== INCLUDE VIDEO PROPERTY INSPECTION ===")
    print(f"Manifest videos: {len(paths)}")
    print("Probing video headers and start/middle/end frames...")

    rows = []
    for number, relative_path in enumerate(paths, start=1):
        rows.append(inspect_video(relative_path))
        if number % 50 == 0 or number == len(paths):
            print(f"Inspected {number}/{len(paths)} videos")

    report = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(CSV_REPORT, index=False)

    unreadable = report[~report["readable"]]
    durations = report["duration_seconds"].dropna()
    fps_values = report["fps"].dropna()
    width_height = report.dropna(subset=["width", "height"])

    summary = {
        "dataset": "ai4bharat/INCLUDE",
        "scope": "515 paths in the cleaned three-category manifest; no videos modified",
        "videos_in_manifest": len(paths),
        "files_found": int(report["exists"].sum()),
        "videos_readable_by_opencv_probe": int(report["readable"].sum()),
        "videos_with_issues": int(len(unreadable)),
        "issue_counts": {
            str(key): int(value)
            for key, value in report.loc[report["issue"] != "", "issue"].value_counts().items()
        },
        "resolution_counts": {
            f"{int(width)}x{int(height)}": int(count)
            for (width, height), count in width_height.groupby(["width", "height"]).size().items()
        },
        "fps_min": round(float(fps_values.min()), 4) if not fps_values.empty else None,
        "fps_median": round(float(fps_values.median()), 4) if not fps_values.empty else None,
        "fps_max": round(float(fps_values.max()), 4) if not fps_values.empty else None,
        "duration_seconds_min": round(float(durations.min()), 3) if not durations.empty else None,
        "duration_seconds_median": round(float(durations.median()), 3) if not durations.empty else None,
        "duration_seconds_max": round(float(durations.max()), 3) if not durations.empty else None,
        "csv_report": str(CSV_REPORT),
        "note": "OpenCV probes the first, middle and final frame; this is not a full decode of every frame.",
    }
    JSON_REPORT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== INSPECTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nDetailed report:", CSV_REPORT)
    print("Summary report: ", JSON_REPORT)
    print("No video files were modified.")


if __name__ == "__main__":
    main()
