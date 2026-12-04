from pathlib import Path
import pyarrow.parquet as pq

files = sorted(Path("data/pathvqa/data").glob("train-*.parquet"))

print("Training shards:", len(files))

for file in files[:1]:
    table = pq.read_table(file)
    print("\nColumns:")
    print(table.schema)

    print("\nFirst record:")
    row = table.slice(0, 1).to_pylist()[0]

    for key, value in row.items():
        if isinstance(value, dict):
            print(key, ":", {k: type(v).__name__ for k, v in value.items()})
        else:
            print(key, ":", str(value)[:300])