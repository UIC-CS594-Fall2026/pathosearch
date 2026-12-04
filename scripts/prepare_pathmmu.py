
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "pathmmu" / "data.json"
IMAGE_DIR = ROOT / "data" / "pathmmu" / "images"
OUTPUT_DIR = ROOT / "data" / "manifests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    dataset = json.load(f)

rows = []

for group, splits in dataset.items():
    for split, records in splits.items():
        for record in records:
            image_name = record.get("img")
            image_path = IMAGE_DIR / image_name if image_name else None
            available = image_path is not None and image_path.exists()

            rows.append({
                "source": "PathMMU",
                "group": group,
                "split": split,
                "question_id": record.get("No"),
                "image_id": Path(image_name).stem if image_name else None,
                "image_path": str(image_path.relative_to(ROOT)) if available else None,
                "image_available": available,
                "question": record.get("question"),
                "options": json.dumps(record.get("options"), ensure_ascii=False),
                "answer": record.get("answer"),
                "explanation": record.get("explanation")
            })

df = pd.DataFrame(rows)
output_file = OUTPUT_DIR / "pathmmu_manifest.csv"
df.to_csv(output_file, index=False)

print("Total questions:", len(df))
print("\nQuestions by group and split:")
print(df.groupby(["group", "split"]).size().to_string())

print("\nImage availability:")
print(df.groupby("group")["image_available"].agg(["count", "sum"]).to_string())

print("\nManifest:", output_file)
