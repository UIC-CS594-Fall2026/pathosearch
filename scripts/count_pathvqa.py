from pathlib import Path
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent.parent
data_dir = root / "data/pathvqa/data"

total = 0

for file in sorted(data_dir.glob("*.parquet")):
    table = pq.read_table(file, columns=["question", "answer"])
    count = table.num_rows
    total += count
    print(f"{file.name}: {count:,} records")

print(f"\nTotal records: {total:,}")