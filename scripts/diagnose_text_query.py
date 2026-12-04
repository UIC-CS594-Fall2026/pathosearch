
import numpy as np

from pathosearch.encoder import get_encoder
from pathosearch.store import Store


QUERY = "Signet ring cells in gastric tissue"

TARGET_ID = "arch_4cd69016-0540-4289-a534-18941f911f0c"


def show_results(title, results):
    print(f"\n{'=' * 90}")
    print(title)
    print("=" * 90)

    for rank, item in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"ID: {item['id']}")
        print(f"Source: {item.get('source', '')}")
        print(f"Score: {item['score']:.4f}")
        print(f"Caption: {item.get('caption', '')[:350]}")


def main():
    encoder = get_encoder()
    store = Store()

    query_vector = np.asarray(
        encoder.texts([QUERY])[0],
        dtype=np.float32,
    )

    # Cross-modal: text query against image embeddings.
    image_results = store.search(
        query_vector,
        modality="image",
        limit=10,
    )

    show_results("TEXT-TO-IMAGE: TOP 10", image_results)

    # Same-modal: text query against text embeddings.
    text_results = store.search(
        query_vector,
        modality="text",
        limit=10,
    )

    show_results("TEXT-TO-TEXT: TOP 10", text_results)

    # Compare both embeddings for the exact target record.
    matches = store.metadata[
        store.metadata["id"].astype(str) == TARGET_ID
    ]

    print("\n" + "=" * 90)
    print("TARGET IMAGE AND TEXT EMBEDDING COMPARISON")
    print("=" * 90)

    if matches.empty:
        print("Target record not found.")
        return

    idx = int(matches.index[0])

    target_image_vector = np.asarray(
        store.image_vectors[idx],
        dtype=np.float32,
    )

    target_text_vector = np.asarray(
        store.text_vectors[idx],
        dtype=np.float32,
    )

    image_score = float(
        np.dot(query_vector, target_image_vector)
    )

    text_score = float(
        np.dot(query_vector, target_text_vector)
    )

    print("Target:", TARGET_ID)
    print("Caption:", matches.iloc[0]["caption"])
    print(f"Query vs target IMAGE embedding: {image_score:.4f}")
    print(f"Query vs target TEXT embedding:  {text_score:.4f}")


if __name__ == "__main__":
    main()
