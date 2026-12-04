
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data/pathmmu/data.json"
ZIP_FILE = ROOT / "data/pathmmu/images.zip"

with open(DATA_FILE, encoding="utf-8") as f:
    data = json.load(f)

with zipfile.ZipFile(ZIP_FILE) as archive:
    archived = {
        Path(name).name
        for name in archive.namelist()
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    }

all_referenced = set()

for group, splits in data.items():
    referenced = {
        record["img"]
        for records in splits.values()
        if isinstance(records, list)
        for record in records
        if record.get("img")
    }

    matched = referenced & archived
    missing = referenced - archived

    all_referenced.update(referenced)

    print(f"\n{group}")
    print("Unique images:", len(referenced))
    print("Available:", len(matched))
    print("Missing:", len(missing))

print("\nOVERALL")
print("Unique images:", len(all_referenced))
print("Images in ZIP:", len(archived))
