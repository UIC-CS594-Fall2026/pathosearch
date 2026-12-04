
from pathlib import Path
import csv
import hashlib
import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/pathvqa/data"
IMAGE_DIR = ROOT / "data/pathvqa/images"
MANIFEST_DIR = ROOT / "data/manifests"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

images = {}
qa_rows = []

files = sorted(DATA_DIR.glob("*.parquet"))

for file in files:
    split = file.name.split("-")[0]
    table = pq.read_table(file)

    for row in table.to_pylist():
        image = row["image"]
        image_bytes = image["bytes"] if image else None

        if not image_bytes:
            continue

        image_id = hashlib.sha256(image_bytes).hexdigest()

        if image_id not in images:
            pil_image = Image.open(BytesIO(image_bytes))
            image_format = pil_image.format or "PNG"
            extension = image_format.lower()
            image_path = IMAGE_DIR / f"{image_id}.{extension}"

            pil_image.save(image_path)

            images[image_id] = {
                "image_id": image_id,
                "image_path": str(image_path.relative_to(ROOT)),
                "format": image_format,
                "splits": set()
            }

        images[image_id]["splits"].add(split)

        qa_rows.append({
            "image_id": image_id,
            "split": split,
            "question": row["question"] or "",
            "answer": row["answer"] or ""
        })

with open(MANIFEST_DIR / "images.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image_id", "image_path", "format", "splits"]
    )
    writer.writeheader()

    for item in images.values():
        writer.writerow({
            **item,
            "splits": "|".join(sorted(item["splits"]))
        })

with open(MANIFEST_DIR / "qa_pairs.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image_id", "split", "question", "answer"]
    )
    writer.writeheader()
    writer.writerows(qa_rows)

overlaps = {
    image_id: item["splits"]
    for image_id, item in images.items()
    if len(item["splits"]) > 1
}

print(f"Images extracted: {len(images):,}")
print(f"QA records exported: {len(qa_rows):,}")
print(f"Cross-split image overlaps: {len(overlaps):,}")
print(f"Images directory: {IMAGE_DIR}")
print(f"Image manifest: {MANIFEST_DIR / 'images.csv'}")
print(f"QA manifest: {MANIFEST_DIR / 'qa_pairs.csv'}")
