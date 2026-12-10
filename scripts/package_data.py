
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
FRAMES = DATA / "frames"
MANIFEST = DATA / "processed.csv"
ARCHIVE = ROOT / "data" / "processed_data.zip"

EXPECTED = {"train": 366, "val": 44, "test": 105}

print("=== CHECKING DATA BEFORE PACKAGING ===")

for split, expected in EXPECTED.items():
    folder = FRAMES / split
    files = list(folder.rglob("*.npz")) if folder.exists() else []

    print(f"{split}: {len(files)}/{expected}")

    if len(files) != expected:
        raise RuntimeError(f"Incorrect file count in {split}")

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

print("\n=== CREATING DATASET ARCHIVE ===")

with ZipFile(ARCHIVE, "w", compression=ZIP_STORED, allowZip64=True) as archive:
    for split in EXPECTED:
        for file in sorted((FRAMES / split).rglob("*.npz")):
            archive.write(file, file.relative_to(ROOT))

    archive.write(MANIFEST, MANIFEST.relative_to(ROOT))

with ZipFile(ARCHIVE, "r") as archive:
    bad_file = archive.testzip()

    if bad_file:
        raise RuntimeError(f"Archive verification failed: {bad_file}")

    file_count = len(archive.namelist())

size_gb = ARCHIVE.stat().st_size / (1024 ** 3)

print("\n=== PACKAGE VERIFIED ===")
print("Archive:", ARCHIVE)
print(f"Size: {size_gb:.2f} GB")
print("Files:", file_count)
print("CRC check: Passed")
