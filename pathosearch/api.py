
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .graph import SearchGraph
from .store import Store


app = FastAPI(
    title="PathoSearch",
    version="0.3.0",
)


@lru_cache(maxsize=1)
def engine():
    return SearchGraph(Store())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/facets")
def facets():
    frame = engine().store.metadata

    return {
        "organs": sorted(set(frame["organ"].astype(str)) - {""}),
        "sources": sorted(set(frame["source"].astype(str)) - {""}),
    }


@app.get("/image/{item_id}")
def image(item_id: str):
    frame = engine().store.metadata

    matches = frame.loc[
        frame["id"].astype(str) == item_id
    ]

    if matches.empty:
        raise HTTPException(404, "Image not found")

    path = Path(matches.iloc[0]["image_path"])

    if not path.is_file():
        raise HTTPException(404, "Image file missing")

    return FileResponse(path)


@app.post("/search")
def search(
    text: str = Form(""),
    organ: str = Form(""),
    source: str = Form(""),
    top_k: int = Form(8, ge=1, le=50),
    generate: bool = Form(True),
    fusion_strategy: str = Form("weighted"),
    image_weight: float = Form(0.5, ge=0.0, le=1.0),
    image: UploadFile | None = File(None),
):
    temp_path = None

    try:
        if fusion_strategy not in ("rrf", "weighted", "rrf_rerank"):
            raise HTTPException(400, "Invalid fusion strategy")

        query_text = (text or "").strip()

        if image is not None and image.filename:
            suffix = Path(image.filename).suffix.lower()

            if suffix not in (
                ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"
            ):
                raise HTTPException(400, "Unsupported image format")

            with NamedTemporaryFile(
                delete=False,
                suffix=suffix,
            ) as temp:
                shutil.copyfileobj(image.file, temp)
                temp_path = temp.name

        has_image = temp_path is not None
        has_text = bool(query_text)

        if not has_image and not has_text:
            raise HTTPException(400, "Provide an image or text")

        expected_mode = (
            "hybrid" if has_image and has_text
            else "image" if has_image
            else "text"
        )

        print("\n========== PATHOSEARCH API ==========")
        print("Image received:", has_image)
        print("Text received:", repr(query_text))
        print("Expected search mode:", expected_mode)
        print("Ranking strategy:", fusion_strategy)
        print("=====================================\n")

        result = engine().search(
            image_path=temp_path,
            text=query_text or None,
            organ=organ or None,
            source=source or None,
            top_k=top_k,
            generate=generate,
            fusion_strategy=fusion_strategy,
            image_weight=image_weight,
        )

        print("LangGraph returned mode:", result.get("mode"))

        if result.get("mode") != expected_mode:
            raise HTTPException(
                500,
                f"Search mode mismatch: expected {expected_mode}, "
                f"received {result.get('mode')}",
            )

        return result

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc

    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
