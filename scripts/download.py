"""Download a small, verified subset of the official INCLUDE video archives.

Run from the project root:
    python scripts/download.py

Downloads only the Greetings, Pronouns, and Animals archive parts.
Downloads are resumable (.part files are retained after interruption).
This script does NOT extract ZIP files.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECORD_ID = 4010759
RECORD_API = f"https://zenodo.org/api/records/{RECORD_ID}"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "include_archives"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_PATH = REPORT_DIR / "download_log.json"

SELECTED_FILES = [
    "Greetings_1of2.zip",
    "Greetings_2of2.zip",
    "Pronouns_1of2.zip",
    "Pronouns_2of2.zip",
    "Animals_1of2.zip",
    "Animals_2of2.zip",
]
USER_AGENT = "Project27-INCLUDE-selective-download/1.0"
CHUNK_SIZE = 8 * 1024 * 1024


def checksum_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(value: str | None) -> tuple[str, str] | None:
    if not value or ":" not in value:
        return None
    algorithm, expected = value.split(":", 1)
    algorithm = algorithm.lower().strip()
    if algorithm not in hashlib.algorithms_available:
        return None
    return algorithm, expected.strip().lower()


def get_download_url(file_item: dict[str, Any], filename: str) -> str:
    links = file_item.get("links") or {}
    url = links.get("download") or links.get("content")
    if url:
        return str(url)
    # Zenodo's record file download endpoint; used only if the API omits download links.
    return f"https://zenodo.org/records/{RECORD_ID}/files/{quote(filename)}?download=1"


def verify_file(path: Path, expected_size: int, checksum: str | None) -> tuple[bool, str]:
    if not path.exists():
        return False, "file does not exist"
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        return False, f"size mismatch: {actual_size} bytes, expected {expected_size} bytes"
    parsed = parse_checksum(checksum)
    if parsed:
        algorithm, expected_hash = parsed
        actual_hash = checksum_file(path, algorithm)
        if actual_hash.lower() != expected_hash:
            return False, f"{algorithm} checksum mismatch"
    return True, "size and available checksum verified"


def download_one(
    session: requests.Session,
    filename: str,
    url: str,
    expected_size: int,
    checksum: str | None,
) -> dict[str, Any]:
    final_path = OUTPUT_DIR / filename
    part_path = OUTPUT_DIR / f"{filename}.part"

    if final_path.exists():
        ok, reason = verify_file(final_path, expected_size, checksum)
        if ok:
            print(f"Already present and verified: {filename}")
            return {"file": filename, "status": "already_verified", "bytes": expected_size}
        print(f"Existing file failed verification ({reason}); downloading again.")
        final_path.unlink()

    offset = part_path.stat().st_size if part_path.exists() else 0
    if offset > expected_size:
        part_path.unlink()
        offset = 0

    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    print(f"\nDownloading {filename} ({expected_size / (1024**3):.2f} GiB)...")
    response = session.get(url, headers=headers, stream=True, timeout=(30, 180))
    try:
        response.raise_for_status()
        # A server may ignore Range and return the complete file with status 200.
        append_mode = offset > 0 and response.status_code == 206
        if offset > 0 and response.status_code == 200:
            print("Server did not resume the partial file; restarting this archive.")
            offset = 0
        mode = "ab" if append_mode else "wb"
        downloaded = offset if append_mode else 0
        last_report = downloaded

        with part_path.open(mode) as output:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 256 * 1024 * 1024:
                    percent = downloaded * 100 / expected_size if expected_size else 0
                    print(f"  {downloaded / (1024**3):.2f} / {expected_size / (1024**3):.2f} GiB ({percent:.1f}%)")
                    last_report = downloaded
            output.flush()

    finally:
        response.close()

    ok, reason = verify_file(part_path, expected_size, checksum)
    if not ok:
        raise RuntimeError(f"Verification failed for {filename}: {reason}. Partial file retained for diagnosis/resume.")

    part_path.replace(final_path)
    print(f"Verified: {filename}")
    return {"file": filename, "status": "downloaded_and_verified", "bytes": expected_size}


def main() -> int:
    if not (PROJECT_ROOT / "data" / "metadata" / "include" / "cleaned" / "include.csv").exists():
        raise SystemExit(
            "Cleaned INCLUDE manifest not found. Run scripts/clean.py first, from the project root."
        )

    print("Querying the official Zenodo record...")
    response = requests.get(RECORD_API, headers={"User-Agent": USER_AGENT}, timeout=45)
    response.raise_for_status()
    record = response.json()
    inventory = {item.get("key"): item for item in record.get("files", []) if isinstance(item, dict)}

    missing = [name for name in SELECTED_FILES if name not in inventory]
    if missing:
        raise SystemExit(f"These expected archives were not found in the Zenodo record: {missing}")

    selected = []
    for name in SELECTED_FILES:
        item = inventory[name]
        size = item.get("size")
        if not isinstance(size, int) or size <= 0:
            raise SystemExit(f"Zenodo did not return a valid size for {name}.")
        selected.append({
            "file": name,
            "size_bytes": size,
            "checksum": item.get("checksum"),
            "url": get_download_url(item, name),
        })

    total_bytes = sum(item["size_bytes"] for item in selected)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(OUTPUT_DIR).free

    print("\n=== SELECTED INCLUDE DOWNLOAD PLAN ===")
    print("Categories: Greetings, Pronouns, Animals")
    for item in selected:
        print(f"- {item['file']}: {item['size_bytes'] / (1024**3):.2f} GiB")
    print(f"Total: {total_bytes / (1024**3):.2f} GiB")
    print(f"Free space on target drive: {free_bytes / (1024**3):.2f} GiB")

    if free_bytes < total_bytes + 512 * 1024 * 1024:
        raise SystemExit("Not enough free space for the selected ZIP downloads plus a safety margin.")

    answer = input("\nDownload these six ZIP archives now? Type YES to proceed: ").strip()
    if answer != "YES":
        print("Cancelled. No video archives were downloaded.")
        return 0

    results: list[dict[str, Any]] = []
    with requests.Session() as session:
        for item in selected:
            result = download_one(
                session=session,
                filename=item["file"],
                url=item["url"],
                expected_size=item["size_bytes"],
                checksum=item.get("checksum"),
            )
            results.append(result)

    summary = {
        "zenodo_record_id": RECORD_ID,
        "categories": ["Greetings", "Pronouns", "Animals"],
        "total_selected_bytes": total_bytes,
        "results": results,
        "extracted": False,
        "note": "Only selected archive files were downloaded. ZIP contents have not been extracted.",
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DOWNLOAD COMPLETE ===")
    print(f"Verified archives: {len(results)} / {len(SELECTED_FILES)}")
    print(f"Saved directory: {OUTPUT_DIR}")
    print(f"Download report: {REPORT_PATH}")
    print("ZIP files have NOT been extracted.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.RequestException as exc:
        print(f"Network/download error: {exc}", file=sys.stderr)
        print("Any .part file is retained; rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nInterrupted. Any .part file is retained; rerun to resume.", file=sys.stderr)
        raise SystemExit(130)
