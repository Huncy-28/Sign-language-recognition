
from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
import zipfile

from collections import Counter
from pathlib import Path, PurePosixPath


# Resolve project root independently of the terminal working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_DIR = PROJECT_ROOT / "data" / "raw" / "include_archives"
EXTRACT_DIR = PROJECT_ROOT / "data" / "raw" / "include_videos"

MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "include"
    / "experiments"
    / "selected.csv"
)

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

ARCHIVES = [
    "Greetings_1of2.zip",
    "Greetings_2of2.zip",
    "Pronouns_1of2.zip",
    "Pronouns_2of2.zip",
    "Animals_1of2.zip",
    "Animals_2of2.zip",
]

VIDEO_EXTENSIONS = {
    ".mov",
    ".mp4",
    ".avi",
    ".mkv",
    ".mpeg",
    ".mpg",
}


def normalise_path(value: str) -> str:
    """Normalize relative paths for reliable manifest matching."""

    value = (
        unicodedata.normalize("NFC", str(value))
        .strip()
        .replace("\\", "/")
    )

    while value.startswith("./"):
        value = value[2:]

    parts = [
        part
        for part in PurePosixPath(value).parts
        if part not in ("", ".")
    ]

    return "/".join(parts).casefold()


def safe_member_path(name: str) -> Path:
    """Resolve a ZIP member safely inside the extraction directory."""

    cleaned = name.replace("\\", "/")
    posix = PurePosixPath(cleaned)

    if (
        not cleaned.strip()
        or posix.is_absolute()
        or ".." in posix.parts
    ):
        raise ValueError(f"Unsafe ZIP path: {name!r}")

    if re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"Drive-qualified ZIP path: {name!r}")

    extraction_root = EXTRACT_DIR.resolve()

    destination = (
        extraction_root / Path(*posix.parts)
    ).resolve()

    try:
        destination.relative_to(extraction_root)
    except ValueError as exc:
        raise ValueError(
            f"ZIP path escapes extraction folder: {name!r}"
        ) from exc

    return destination


def load_manifest() -> tuple[list[dict[str, str]], str]:
    """Load the selected manifest and validate its path column."""

    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST}"
        )

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []

        path_column = next(
            (
                column
                for column in fieldnames
                if column.strip().casefold() == "video_path"
            ),
            None,
        )

        if not path_column:
            raise ValueError(
                "Could not find a 'video_path' column "
                f"in the manifest. Columns found: {fieldnames}"
            )

        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("Manifest contains no records.")

    blank_paths = [
        index + 2
        for index, row in enumerate(rows)
        if not row.get(path_column, "").strip()
    ]

    if blank_paths:
        raise ValueError(
            f"Blank video paths found at CSV rows: {blank_paths[:20]}"
        )

    return rows, path_column


def extract_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
) -> None:
    """Extract one file using a temporary file to avoid partial outputs."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(
            f"Expected file but found directory: {destination}"
        )

    temporary = destination.with_name(
        destination.name + ".extracting"
    )

    try:
        if temporary.exists():
            temporary.unlink()

        with archive.open(info, "r") as source:
            with temporary.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)

                    if not chunk:
                        break

                    target.write(chunk)

        # Replace destination only after extraction succeeds.
        temporary.replace(destination)

    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    print("=== EXTRACT INCLUDE VIDEOS AND MATCH MANIFEST ===")

    print(f"Archive folder: {ARCHIVE_DIR}")
    print(f"Extraction folder: {EXTRACT_DIR}")
    print(f"Manifest: {MANIFEST}")

    # Check all required archives.
    missing_archives = [
        name
        for name in ARCHIVES
        if not (ARCHIVE_DIR / name).is_file()
    ]

    if missing_archives:
        raise FileNotFoundError(
            f"Missing archive(s): {', '.join(missing_archives)}"
        )

    # Load and validate manifest.
    manifest_rows, path_column = load_manifest()

    manifest_paths = [
        row[path_column]
        for row in manifest_rows
    ]

    manifest_keys = [
        normalise_path(path)
        for path in manifest_paths
    ]

    manifest_counter = Counter(manifest_keys)

    duplicate_manifest_paths = [
        path
        for path, count in manifest_counter.items()
        if count > 1
    ]

    if duplicate_manifest_paths:
        raise ValueError(
            "Duplicate video paths found in manifest: "
            f"{duplicate_manifest_paths[:20]}"
        )

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    archive_video_entries = []
    seen_archive_keys = {}

    extracted_count = 0
    archive_summaries = []

    # Process all six archives.
    for archive_name in ARCHIVES:

        archive_path = ARCHIVE_DIR / archive_name

        print(f"\nInspecting and extracting: {archive_name}")

        try:
            with zipfile.ZipFile(
                archive_path,
                "r",
            ) as archive:

                # Verify archive integrity before extraction.
                bad_member = archive.testzip()

                if bad_member is not None:
                    raise zipfile.BadZipFile(
                        f"CRC check failed for {bad_member}"
                    )

                file_infos = [
                    info
                    for info in archive.infolist()
                    if not info.is_dir()
                ]

                video_infos = [
                    info
                    for info in file_infos
                    if PurePosixPath(
                        info.filename.replace("\\", "/")
                    ).suffix.casefold() in VIDEO_EXTENSIONS
                ]

                current_extracted = 0

                for info in file_infos:

                    destination = safe_member_path(
                        info.filename
                    )

                    relative = destination.relative_to(
                        EXTRACT_DIR.resolve()
                    ).as_posix()

                    key = normalise_path(relative)

                    if key in seen_archive_keys:
                        raise ValueError(
                            "Duplicate archive path found: "
                            f"{relative} "
                            f"(also in {seen_archive_keys[key]})"
                        )

                    seen_archive_keys[key] = archive_name

                    # Extract safely.
                    extract_member(
                        archive,
                        info,
                        destination,
                    )

                    current_extracted += 1

                    if (
                        PurePosixPath(relative).suffix.casefold()
                        in VIDEO_EXTENSIONS
                    ):
                        archive_video_entries.append(
                            (
                                relative,
                                archive_name,
                                info.file_size,
                            )
                        )

                extracted_count += current_extracted

                archive_summaries.append({
                    "archive": archive_name,
                    "files_extracted": current_extracted,
                    "video_files": len(video_infos),
                    "crc_check": "passed",
                    "status": "extracted",
                })

                print(
                    f"  Files extracted: {current_extracted}"
                )

                print(
                    f"  Video files: {len(video_infos)}"
                )

                print("  CRC check: passed")

        except (
            zipfile.BadZipFile,
            OSError,
            ValueError,
        ) as exc:

            print(
                f"ERROR while processing {archive_name}: {exc}",
                file=sys.stderr,
            )

            print(
                "Stop here and investigate before training.",
                file=sys.stderr,
            )

            return 1

    # Build extracted video index.
    extracted_by_key = {}

    for relative, archive_name, size in archive_video_entries:

        key = normalise_path(relative)

        extracted_by_key[key] = (
            relative,
            archive_name,
            size,
        )

    manifest_key_set = set(manifest_keys)
    extracted_key_set = set(extracted_by_key)

    matched_keys = manifest_key_set & extracted_key_set
    missing_keys = manifest_key_set - extracted_key_set
    extra_keys = extracted_key_set - manifest_key_set

    # Reconcile manifest and extracted files.
    reconciliation_rows = []

    for row in manifest_rows:

        original_path = row[path_column]
        key = normalise_path(original_path)

        extracted = extracted_by_key.get(key)

        reconciliation_rows.append({
            "status": (
                "matched"
                if extracted
                else "missing_in_archives"
            ),
            "video_path": original_path,
            "matched_extracted_path": (
                extracted[0] if extracted else ""
            ),
            "source_archive": (
                extracted[1] if extracted else ""
            ),
            "file_size_bytes": (
                extracted[2] if extracted else ""
            ),
        })

    for key in sorted(extra_keys):

        relative, archive_name, size = extracted_by_key[key]

        reconciliation_rows.append({
            "status": "archive_video_not_in_clean_manifest",
            "video_path": relative,
            "matched_extracted_path": relative,
            "source_archive": archive_name,
            "file_size_bytes": size,
        })

    # Save reconciliation CSV.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_report = REPORT_DIR / "path_matches.csv"

    fields = [
        "status",
        "video_path",
        "matched_extracted_path",
        "source_archive",
        "file_size_bytes",
    ]

    with csv_report.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(reconciliation_rows)

    # Save extraction summary.
    summary = {
        "dataset": "ai4bharat/INCLUDE",
        "selected_categories": [
            "Greetings",
            "Pronouns",
            "Animals",
        ],
        "archives": archive_summaries,
        "archive_count": len(archive_summaries),
        "total_files_extracted": extracted_count,
        "archive_video_entries": len(archive_video_entries),
        "manifest_rows": len(manifest_rows),
        "unique_manifest_video_paths": len(manifest_key_set),
        "matched_manifest_paths": len(matched_keys),
        "manifest_paths_missing_from_archives": len(missing_keys),
        "archive_videos_not_in_clean_manifest": len(extra_keys),
        "duplicate_paths_in_manifest": len(duplicate_manifest_paths),
        "extraction_directory": str(EXTRACT_DIR),
        "reconciliation_csv": str(csv_report),
        "note": (
            "Extra archive videos are reported, not deleted. "
            "Missing paths or extra paths must be investigated "
            "before training."
        ),
    }

    json_report = REPORT_DIR / "extract_log.json"

    json_report.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== EXTRACTION AND MATCHING SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\nReports saved:")
    print(f"  {json_report}")
    print(f"  {csv_report}")

    if missing_keys:
        print(
            "\nWARNING: Some manifest paths were not found. "
            "Do not train yet."
        )

    elif extra_keys:
        print(
            "\nNOTE: Extra archive videos were found. "
            "They were preserved for investigation."
        )

    else:
        print(
            "\nAll manifest video paths matched extracted video files."
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except Exception as exc:
        print(
            f"FATAL ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        raise SystemExit(1)
