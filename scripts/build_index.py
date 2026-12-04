
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pathosearch.config import settings
from pathosearch.data import load_manifest
from pathosearch.encoder import get_encoder
from pathosearch.index import make_index, save_index


def save_checkpoint(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=settings.manifest)
    parser.add_argument("--output", type=Path, default=settings.index_dir)
    parser.add_argument("--indexes", nargs="+", default=["flat"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    frame = load_manifest(args.manifest).reset_index(drop=True)

    if frame.empty:
        raise ValueError("No valid image paths in manifest")

    count = len(frame)
    dimension = 512

    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    checkpoint_path = args.output / "build_checkpoint.json"
    image_path = args.output / "images.npy"
    text_path = args.output / "texts.npy"

    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint = None

    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())

        valid = (
            checkpoint["manifest_hash"] == manifest_hash
            and checkpoint["model_name"] == settings.model_name
            and checkpoint["count"] == count
        )

        if not valid:
            raise ValueError(
                "Existing checkpoint does not match this manifest or model. "
                "Remove the checkpoint and partial embeddings before restarting."
            )

        start = checkpoint["next_row"]
        print(f"Resuming from row {start}/{count}")

        images = np.load(image_path, mmap_mode="r+")
        texts = np.load(text_path, mmap_mode="r+")

    else:
        start = 0

        images = np.lib.format.open_memmap(
            image_path, mode="w+", dtype=np.float32,
            shape=(count, dimension)
        )
        texts = np.lib.format.open_memmap(
            text_path, mode="w+", dtype=np.float32,
            shape=(count, dimension)
        )

        save_checkpoint(checkpoint_path, {
            "manifest_hash": manifest_hash,
            "model_name": settings.model_name,
            "count": count,
            "next_row": 0
        })

    encoder = get_encoder()

    for first in range(start, count, args.batch_size):
        last = min(first + args.batch_size, count)
        batch = frame.iloc[first:last]

        image_vectors = encoder.images(
            batch["image_path"].tolist(),
            batch_size=args.batch_size
        )

        text_vectors = encoder.texts(
            batch["caption"].astype(str).tolist(),
            batch_size=args.batch_size
        )

        images[first:last] = image_vectors
        texts[first:last] = text_vectors

        images.flush()
        texts.flush()

        save_checkpoint(checkpoint_path, {
            "manifest_hash": manifest_hash,
            "model_name": settings.model_name,
            "count": count,
            "next_row": last
        })

        print(f"Embedded {last}/{count} records")

    del images
    del texts

    image_vectors = np.load(image_path)
    text_vectors = np.load(text_path)

    frame.to_json(
        args.output / "metadata.json",
        orient="records",
        indent=2
    )

    (args.output / "config.json").write_text(json.dumps({
        "model_name": settings.model_name,
        "count": count,
        "dimension": dimension
    }, indent=2))

    for modality, vectors in [
        ("image", image_vectors),
        ("text", text_vectors)
    ]:
        for kind in args.indexes:
            index = make_index(vectors, kind)
            save_index(
                index,
                args.output / f"{modality}_{kind}.faiss"
            )
            print(f"{modality} {kind}: {index.ntotal} vectors")

    checkpoint_path.unlink(missing_ok=True)

    print(f"\nIndex build complete. Total records: {count}")


if __name__ == "__main__":
    main()
