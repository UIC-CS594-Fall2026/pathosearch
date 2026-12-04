
from pathlib import Path
from collections import Counter
import hashlib
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent.parent
data_dir = root / "data/pathvqa/data"

image_hashes = set()
split_hashes = {}
split_records = Counter()
missing_images = Counter()

for file in sorted(data_dir.glob("*.parquet")):
    split = file.name.split("-")[0]
    split_hashes[split] = split_hashes.get(split, set())

    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(columns=["image"], batch_size=256):
        for image in batch.column(0).to_pylist():
            split_records[split] += 1

            if not image or not image.get("bytes"):
                missing_images[split] += 1
                continue

            digest = hashlib.sha256(image["bytes"]).hexdigest()
            image_hashes.add(digest)
            split_hashes[split].add(digest)

print("Records by split:")
for split, count in split_records.items():
    print(f"{split}: {count:,}")

print(f"\nUnique images across dataset: {len(image_hashes):,}")

print("\nUnique images by split:")
for split, hashes in split_hashes.items():
    print(f"{split}: {len(hashes):,}")

print("\nMissing images:")
for split, count in missing_images.items():
    print(f"{split}: {count:,}")

splits = list(split_hashes)
print("\nCross-split image overlap:")
for i, first in enumerate(splits):
    for second in splits[i + 1:]:
        overlap = split_hashes[first] & split_hashes[second]
        print(f"{first} vs {second}: {len(overlap):,}")
