
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ROOT / "data" / "manifests"

pathvqa = pd.read_csv(MANIFESTS / "images.csv")
arch = pd.read_csv(MANIFESTS / "arch_manifest.csv")
pathmmu = pd.read_csv(MANIFESTS / "pathmmu_manifest.csv")

def ids(df, column):
    return set(df[column].dropna().astype(str))

pathvqa_ids = ids(pathvqa, "image_id")
arch_ids = ids(arch, "image_id")
pathmmu_ids = ids(pathmmu[pathmmu["image_available"] == True], "image_id")

print("Unique image IDs")
print("PathVQA:", len(pathvqa_ids))
print("ARCH:", len(arch_ids))
print("PathMMU available:", len(pathmmu_ids))

print("\nImage ID overlap")
print("PathVQA ∩ ARCH:", len(pathvqa_ids & arch_ids))
print("PathVQA ∩ PathMMU:", len(pathvqa_ids & pathmmu_ids))
print("ARCH ∩ PathMMU:", len(arch_ids & pathmmu_ids))
