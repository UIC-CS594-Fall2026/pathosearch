
from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    model_name: str = os.getenv(
        "PLIP_MODEL", "vinid/plip"
    )
    manifest: Path = Path(
        os.getenv("PATHO_MANIFEST", "data/manifest.csv")
    )
    index_dir: Path = Path(
        os.getenv("PATHO_INDEX_DIR", "artifacts")
    )
    index_type: str = os.getenv(
        "PATHO_INDEX_TYPE", "flat"
    )
    device: str = os.getenv(
        "PATHO_DEVICE", "auto"
    )
    max_retries: int = int(
        os.getenv("PATHO_MAX_RETRIES", "1")
    )
    top_k: int = int(
        os.getenv("PATHO_TOP_K", "8")
    )
    candidate_factor: int = int(
        os.getenv("PATHO_CANDIDATE_FACTOR", "5")
    )
    min_score: float = float(
        os.getenv("PATHO_MIN_SCORE", "0.20")
    )
    min_text_score: float = float(
        os.getenv("PATHO_MIN_TEXT_SCORE", "0.65")
    )
    weak_image_score: float = float(
        os.getenv("PATHO_WEAK_IMAGE_SCORE", "0.85")
    )
    lex_weight: float = float(
        os.getenv("PATHO_LEX_WEIGHT", "0.5")
    )
    min_image_score: float = float(
        os.getenv("PATHO_MIN_IMAGE_SCORE", "0.90")
    )
    min_margin: float = float(
        os.getenv("PATHO_MIN_MARGIN", "0.0")
    )


settings = Settings()
