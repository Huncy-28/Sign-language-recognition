
"""Inspect selected INCLUDE ZIP archives without extracting them.

Run from any working directory:
    python scripts/verify.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_DIR = ROOT / "data" / "raw" / "include_archives"
REPORT_DIR = ROOT / "outputs" / "reports"
REPORT_PATH = REPORT_DIR / "zip_report.json"

ARCHIVES = [
    "Greetings_1of2.zip",
    "Greetings_2of2.zip",
    "Pronouns_1of2.zip",
    "Pronouns_2of2.zip",
    "Animals_1of2.zip",
    "Animals_2of2.zip",
]

VIDEO_EXTS = {
    ".mp4", ".mov", ".avi", ".mkv",
    ".mpeg", ".mpg", ".webm", ".m4v",
}


def main() -> int:
    if not ARCHIVE_DIR.is_dir():
        raise SystemExit(f"Archive folder not found: {ARCHIVE_DIR}")

    missing = [
        name for name in ARCHIVES
        if not (ARCHIVE_DIR / name).is_file()
    ]

    if missing:
        raise SystemExit(
            f"Missing archive(s): {', '.join(missing)}"
        )

    report = {
        "archive_dir": str(ARCHIVE_DIR),
        "archives": [],
        "all_archives_present": True,
        "all_archives_crc_verified": True,
    }

    print("=== ZIP CONTENTS AND INTEGRITY CHECK ===")

    for name in ARCHIVES:
        path = ARCHIVE_DIR / name

        try:
            with ZipFile(path, "r") as archive:

                # Verify CRC integrity of every archive member.
                bad_file = archive.testzip()

                if bad_file:
                    raise SystemExit(
                        f"CRC verification failed in {name}: {bad_file}"
                    )

                members = [
                    info for info in archive.infolist()
                    if not info.is_dir()
                ]

                video_members = [
                    info for info in members
                    if PurePosixPath(info.filename).suffix.lower()
                    in VIDEO_EXTS
                ]

                top_folders = Counter(
                    PurePosixPath(info.filename).parts[0]
                    for info in members
                    if PurePosixPath(info.filename).parts
                )

                unsafe = [
                    info.filename for info in members
                    if PurePosixPath(info.filename).is_absolute()
                    or ".." in PurePosixPath(info.filename).parts
                ]

                item = {
                    "archive": name,
                    "size_bytes": path.stat().st_size,
                    "member_files": len(members),
                    "video_files": len(video_members),
                    "top_level_paths": dict(
                        top_folders.most_common(15)
                    ),
                    "sample_video_paths": [
                        info.filename for info in video_members[:8]
                    ],
                    "unsafe_paths": unsafe[:20],
                    "zip_opened_successfully": True,
                    "crc_verified": True,
                }

                report["archives"].append(item)

                print(f"\n{name}")
                print(f"  Files inside: {len(members):,}")
                print(f"  Video files:  {len(video_members):,}")
                print("  CRC check:    Passed")

                print("  Main folders:")
                for folder, count in top_folders.most_common(8):
                    print(f"    {folder}: {count:,}")

                if video_members:
                    print("  Sample video paths:")
                    for info in video_members[:3]:
                        print(f"    {info.filename}")

                if unsafe:
                    print(
                        f"  WARNING: {len(unsafe)} unsafe archive paths detected"
                    )

        except BadZipFile as exc:
            raise SystemExit(
                f"Invalid ZIP archive: {name}: {exc}"
            ) from exc

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== VERIFICATION COMPLETE ===")
    print(f"Archives inspected: {len(report['archives'])}/{len(ARCHIVES)}")
    print("CRC verification: Passed")
    print(f"Report: {REPORT_PATH}")
    print("No files were extracted or modified.")

    return 0


if __name__ == "__main__":
    main()
