
# Dataset Preparation Scripts

These scripts support the INCLUDE dataset acquisition, inspection, preprocessing, and packaging workflow.

## Script inventory

| Script | Purpose |
|---|---|
| `download.py` | Download selected INCLUDE archives |
| `archives.py` | Inspect archive information |
| `verify.py` | Verify ZIP contents and CRC integrity |
| `extract.py` | Extract selected archives |
| `audit.py` | Audit dataset metadata |
| `clean.py` | Clean dataset metadata |
| `manifest.py` | Generate the experiment manifest |
| `video_info.py` | Inspect video properties |
| `sample_frames.py` | Preview frame sampling on one video |
| `prepare_videos.py` | Process videos into sampled frame arrays |
| `check_processed.py` | Validate processed dataset files |
| `package_data.py` | Package and verify processed data |

## Run scripts

Run commands from the project root:

```powershell
python scripts/verify.py
python scripts/video_info.py
python scripts/prepare_videos.py
python scripts/check_processed.py
python scripts/package_data.py
```

## Data locations

- Raw archives: `data/raw/include_archives/`
- Extracted videos: `data/raw/include_videos/`
- Metadata: `data/metadata/include/`
- Processed frames: `data/processed/frames/`
- Processed manifest: `data/processed/processed.csv`
- Dataset archive: `data/processed_data.zip`
- Reports: `outputs/reports/`

Large datasets and generated outputs are excluded from Git where appropriate.
