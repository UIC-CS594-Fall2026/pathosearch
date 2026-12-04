
from pathlib import Path
from huggingface_hub import snapshot_download

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

datasets = {
    "pathvqa": "flaviagiammarino/path-vqa",
    "pathmmu": "jamessyx/PathMMU",
}

for name, repo_id in datasets.items():
    destination = DATA_DIR / name
    print(f"Downloading {name}...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(destination),
    )
    print(f"Saved to {destination}")

print("Downloads completed.")
