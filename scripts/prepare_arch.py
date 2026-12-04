
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARCH_DIR = ROOT / "data" / "arch" / "pubmed_set"
IMAGE_DIR = ARCH_DIR / "images"
CAPTIONS_FILE = ARCH_DIR / "captions.json"
OUTPUT_DIR = ROOT / "data" / "manifests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CAPTIONS_FILE, "r", encoding="utf-8") as f:
    records = json.load(f)

rows = []
missing = []

for record_id, record in records.items():
    image_id = record["uuid"]
    caption = record["caption"]
    image_path = None

    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = IMAGE_DIR / f"{image_id}{extension}"
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        missing.append(image_id)
        continue

    rows.append({
        "image_id": image_id,
        "image_path": str(image_path.relative_to(ROOT)),
        "caption": caption,
        "source": "ARCH",
        "split": "external",
        "record_id": record_id,
        "license": "CC BY-NC-SA 4.0",
        "citation": "Gamper and Rajpoot, 2021"
    })

df = pd.DataFrame(rows)
output_file = OUTPUT_DIR / "arch_manifest.csv"
df.to_csv(output_file, index=False)

print("ARCH records:", len(records))
print("Images matched:", len(df))
print("Missing images:", len(missing))
print("Unique images:", df["image_id"].nunique())
print("Manifest:", output_file)

if missing:
    print("Missing UUID examples:", missing[:10])
