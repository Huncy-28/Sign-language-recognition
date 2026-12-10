"""Inspect the official INCLUDE Zenodo record without downloading video files."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_JSON = OUTPUT_DIR / "archive_list.json"
RECORD_API = "https://zenodo.org/api/records/4010759"


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def main() -> None:
    print("Checking official INCLUDE Zenodo record metadata...")
    try:
        response = requests.get(
            RECORD_API,
            headers={"User-Agent": "Project27-INCLUDE-metadata-audit/1.0"},
            timeout=30,
        )
        response.raise_for_status()
        record: dict[str, Any] = response.json()
    except requests.RequestException as exc:
        raise SystemExit(f"Could not query Zenodo: {exc}") from exc
    except ValueError as exc:
        raise SystemExit("Zenodo returned a response that was not valid JSON.") from exc

    files = record.get("files")
    if not isinstance(files, list):
        raise SystemExit("Zenodo response did not contain the expected 'files' list.")

    inventory = []
    for item in files:
        if not isinstance(item, dict):
            continue
        links = item.get("links") or {}
        size = item.get("size")
        inventory.append(
            {
                "key": item.get("key"),
                "size_bytes": size,
                "size_human": human_size(size) if isinstance(size, int) else None,
                "checksum": item.get("checksum"),
                "download_url": links.get("self"),
            }
        )

    total_bytes = sum(
        item["size_bytes"] for item in inventory if isinstance(item.get("size_bytes"), int)
    )
    result = {
        "record_id": record.get("id"),
        "doi": (record.get("metadata") or {}).get("doi"),
        "title": (record.get("metadata") or {}).get("title"),
        "record_url": record.get("links", {}).get("html"),
        "file_count": len(inventory),
        "total_size_bytes": total_bytes,
        "total_size_human": human_size(total_bytes),
        "files": inventory,
        "downloaded_video_data": False,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== OFFICIAL INCLUDE ZENODO FILE INVENTORY ===")
    print(f"Title: {result['title']}")
    print(f"DOI: {result['doi']}")
    print(f"Files: {result['file_count']}")
    print(f"Total download size: {result['total_size_human']}")
    for item in inventory:
        print(f"- {item['key']}: {item['size_human'] or 'size unavailable'}")
    print(f"\nSaved inventory: {OUTPUT_JSON}")
    print("No video archives were downloaded.")


if __name__ == "__main__":
    main()
