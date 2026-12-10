"""Audit INCLUDE metadata only; this does not download video files.

Run from the project root:
    python scripts/audit.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import requests

DATASET_ID = "ai4bharat/INCLUDE"
API_URL = "https://datasets-server.huggingface.co/parquet"


def main():
    root = Path(__file__).resolve().parents[1]
    metadata_dir = root / "data" / "metadata" / "include"
    reports_dir = root / "outputs" / "reports"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("Requesting INCLUDE metadata file list from Hugging Face...")
    response = requests.get(API_URL, params={"dataset": DATASET_ID}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    parquet_files = payload.get("parquet_files", [])

    if not parquet_files:
        raise RuntimeError(
            "No Parquet files are ready. "
            f"Pending: {payload.get('pending', [])}; failed: {payload.get('failed', [])}"
        )

    frames = []
    for item in parquet_files:
        split = item.get("split", "unknown")
        filename = item.get("filename", f"{split}.parquet")
        local_name = f"{split}_{filename}"
        local_path = metadata_dir / local_name
        url = item.get("url")

        if not url:
            raise RuntimeError(f"Missing Parquet URL in API response: {item}")

        if not local_path.exists() or local_path.stat().st_size == 0:
            print(f"Downloading metadata shard: {local_name}")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with local_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

        df = pd.read_parquet(local_path)
        df["source_split"] = split
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    required = {"parent_label", "label", "video_path", "include_50"}
    missing = required - set(data.columns)
    if missing:
        raise RuntimeError(f"Unexpected metadata schema; missing {sorted(missing)}. Found {list(data.columns)}")

    for col in ["parent_label", "label", "video_path", "source_split"]:
        data[col] = data[col].astype("string").fillna("").str.strip()

    data["include_50"] = (
        data["include_50"].astype("string").str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    valid_paths = data[data["video_path"] != ""]
    duplicate_mask = valid_paths.duplicated("video_path", keep=False)
    path_label_counts = valid_paths.groupby("video_path")["label"].nunique()
    path_split_counts = valid_paths.groupby("video_path")["source_split"].nunique()

    class_counts = data.groupby("label").size().sort_values(ascending=False)
    parent_counts = data.groupby("parent_label").size().sort_values(ascending=False)

    signer_candidates = [
        c for c in data.columns
        if any(token in c.lower() for token in ("signer", "subject", "person", "participant"))
    ]

    report = {
        "dataset": DATASET_ID,
        "scope": "metadata only; video archive not downloaded",
        "metadata_files": len(parquet_files),
        "total_rows": int(len(data)),
        "split_counts": {str(k): int(v) for k, v in data.groupby("source_split").size().items()},
        "unique_labels": int(data["label"].nunique()),
        "unique_parent_labels": int(data["parent_label"].nunique()),
        "blank_label_rows": int((data["label"] == "").sum()),
        "blank_video_path_rows": int((data["video_path"] == "").sum()),
        "unique_nonempty_video_paths": int(valid_paths["video_path"].nunique()),
        "duplicate_video_path_rows": int(duplicate_mask.sum()),
        "duplicate_video_path_values": int(valid_paths.loc[duplicate_mask, "video_path"].nunique()),
        "paths_with_conflicting_labels": int((path_label_counts > 1).sum()),
        "paths_in_multiple_splits": int((path_split_counts > 1).sum()),
        "include_50_true_rows": int((data["include_50"] == True).sum()),
        "include_50_false_rows": int((data["include_50"] == False).sum()),
        "include_50_unknown_rows": int(data["include_50"].isna().sum()),
        "signer_related_columns": signer_candidates,
        "explicit_signer_id_column_present": "signer_id" in data.columns,
        "top_20_labels": {str(k): int(v) for k, v in class_counts.head(20).items()},
        "parent_label_counts": {str(k): int(v) for k, v in parent_counts.items()},
        "warning": (
            "The published metadata schema lists parent_label, label, video_path and include_50. "
            "It does not document signer_id. Do not claim signer-independent evaluation unless "
            "signer identities can be reliably established from source records or additional annotations."
        ),
    }

    csv_path = reports_dir / "records.csv"
    json_path = reports_dir / "audit_summary.json"
    data.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== INCLUDE METADATA AUDIT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nDetailed rows: {csv_path}")
    print(f"Audit JSON:    {json_path}")
    print("No video files were downloaded.")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as exc:
        print(f"Network/API error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
