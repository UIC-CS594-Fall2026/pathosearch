
from pathlib import Path
import pandas as pd

COLUMNS = [
    "id",
    "image_id",
    "image_path",
    "caption",
    "organ",
    "source",
    "split",
    "record_type",
    "text_role",
    "metadata",
]


def load_manifest(path: Path) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    frame = pd.read_csv(path).fillna("")

    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    frame = frame[COLUMNS].copy()

    frame["id"] = frame["id"].astype(str)

    if frame["id"].duplicated().any():
        raise ValueError("Manifest IDs must be unique")

    project_root = Path(__file__).resolve().parent.parent

    def resolve_image(image_path):
        candidate = project_root / "data" / str(image_path)
        return str(candidate.resolve())

    frame["image_path"] = frame["image_path"].map(resolve_image)

    missing_images = ~frame["image_path"].map(
        lambda image_path: Path(image_path).is_file()
    )

    if missing_images.any():
        raise FileNotFoundError(
            f"{missing_images.sum()} image files are missing"
        )

    return frame
