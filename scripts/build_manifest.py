
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / "data" / "manifests"
OUTPUT = ROOT / "data" / "manifest.csv"

images = pd.read_csv(MANIFEST_DIR / "images.csv").fillna("")
qa = pd.read_csv(MANIFEST_DIR / "qa_pairs.csv").fillna("")
arch = pd.read_csv(MANIFEST_DIR / "arch_manifest.csv").fillna("")

rows = []

train_images = images[
    images["splits"].apply(lambda value: set(value.split("|")) == {"train"})
]

train_qa = qa[qa["split"] == "train"]

qa_groups = train_qa.groupby("image_id")

for _, image in train_images.iterrows():
    image_id = str(image["image_id"])
    records = qa_groups.get_group(image_id) if image_id in qa_groups.groups else pd.DataFrame()

    text = "\n".join(
        f"Question: {row.question} Answer: {row.answer}"
        for row in records.itertuples()
        if row.question or row.answer
    )

    rows.append({
        "id": f"pathvqa_{image_id}",
        "image_id": image_id,
        "image_path": str(Path(image["image_path"]).relative_to("data")),
        "caption": text,
        "organ": "",
        "source": "PathVQA",
        "split": "train",
        "record_type": "qa",
        "text_role": "question_answer",
        "metadata": json.dumps({"qa_count": len(records)})
    })

for record in arch.to_dict("records"):
    rows.append({
        "id": f"arch_{record['image_id']}",
        "image_id": str(record["image_id"]),
        "image_path": str(Path(record["image_path"]).relative_to("data")),
        "caption": record["caption"],
        "organ": "",
        "source": "ARCH",
        "split": "external",
        "record_type": "caption",
        "text_role": "image_caption",
        "metadata": json.dumps({
            "record_id": record["record_id"],
            "license": record["license"],
            "citation": record["citation"]
        })
    })

frame = pd.DataFrame(rows)

if frame["id"].duplicated().any():
    raise ValueError("Duplicate manifest IDs detected")

frame["absolute_path"] = frame["image_path"].map(
    lambda path: ROOT / "data" / path
)

missing = frame[~frame["absolute_path"].map(Path.is_file)]

if not missing.empty:
    raise FileNotFoundError(
        f"{len(missing)} image paths are missing:\n"
        f"{missing[['id', 'image_path']].head(10)}"
    )

frame = frame.drop(columns="absolute_path")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
frame.to_csv(OUTPUT, index=False)

print("Unified manifest created:", OUTPUT)
print("\nRecords by source:")
print(frame.groupby("source").size().to_string())
print("\nTotal records:", len(frame))
print("Unique images:", frame["image_id"].nunique())
print("Missing image paths:", 0)
