
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "artifacts" / "semantic_review_arch.csv"
EXPORT_PATH = ROOT / "artifacts" / "semantic_review_arch_completed.csv"

st.set_page_config(
    page_title="PathoSearch — ARCH Semantic Review",
    layout="wide",
)

st.title("PathoSearch — Cross-Dataset Semantic Review")
st.caption("ARCH queries evaluated against the PathVQA training gallery")

if not CSV_PATH.exists():
    st.error(f"Review CSV not found: {CSV_PATH}")
    st.stop()

df = pd.read_csv(CSV_PATH).fillna("")

required_columns = [
    "query_id",
    "query_image_path",
    "query_caption",
    "candidate_id",
    "candidate_image_id",
    "candidate_image_path",
    "candidate_caption",
    "image_rank",
    "image_similarity",
    "text_rank",
    "text_similarity",
    "relevance",
    "reviewer_notes",
]

missing = set(required_columns) - set(df.columns)

if missing:
    st.error(f"Missing CSV columns: {sorted(missing)}")
    st.stop()

df["relevance"] = df["relevance"].astype(str).replace("nan", "")
df["reviewer_notes"] = df["reviewer_notes"].astype(str)


def is_reviewed(value):
    return str(value) in {"0", "1", "2", "3"}


def image_display(path):
    image_path = Path(str(path))

    if not image_path.is_file():
        st.warning(f"Image not found: {image_path}")
        return

    st.image(str(image_path), use_container_width=True)


def save_data():
    df.to_csv(CSV_PATH, index=False)


query_ids = df["query_id"].drop_duplicates().tolist()

if not query_ids:
    st.error("No queries found.")
    st.stop()

reviewed_pairs = int(df["relevance"].apply(is_reviewed).sum())
total_pairs = len(df)

query_status = df.groupby("query_id")["relevance"].apply(
    lambda values: values.apply(is_reviewed).all()
)

reviewed_queries = int(query_status.sum())

col1, col2, col3, col4 = st.columns(4)

col1.metric("ARCH queries", len(query_ids))
col2.metric("Completed queries", reviewed_queries)
col3.metric("Reviewed candidates", reviewed_pairs)
col4.metric("Remaining candidates", total_pairs - reviewed_pairs)

st.progress(reviewed_pairs / max(total_pairs, 1))

st.sidebar.header("Review navigation")

review_filter = st.sidebar.selectbox(
    "Show queries",
    ["All queries", "Incomplete queries", "Completed queries"],
)

if review_filter == "Incomplete queries":
    available_queries = [
        query_id
        for query_id in query_ids
        if not query_status.get(query_id, False)
    ]
elif review_filter == "Completed queries":
    available_queries = [
        query_id
        for query_id in query_ids
        if query_status.get(query_id, False)
    ]
else:
    available_queries = query_ids

if not available_queries:
    st.success("No queries match this filter.")
    st.stop()

if "query_position" not in st.session_state:
    st.session_state.query_position = 0

st.session_state.query_position = min(
    st.session_state.query_position,
    len(available_queries) - 1,
)

selected_position = st.sidebar.selectbox(
    "Select ARCH query",
    range(len(available_queries)),
    index=st.session_state.query_position,
    format_func=lambda i: (
        f"{i + 1}. {available_queries[i]} "
        f"({'Done' if query_status.get(available_queries[i], False) else 'Pending'})"
    ),
)

st.session_state.query_position = selected_position

query_id = available_queries[selected_position]

query_rows = df[df["query_id"] == query_id].copy()

first = query_rows.iloc[0]

st.divider()

st.subheader(
    f"ARCH Query {selected_position + 1} of {len(available_queries)}"
)

left, right = st.columns([1, 1])

with left:
    st.markdown("### ARCH query image")
    image_display(first["query_image_path"])

with right:
    st.markdown("### ARCH caption")
    st.write(first["query_caption"])

st.divider()

st.subheader("PathVQA retrieved candidates")

st.info(
    "Judge whether the candidate represents a similar pathological finding. "
    "Consider organ, tissue, morphology, disease, and staining context. "
    "Do not judge relevance using image similarity alone."
)

st.markdown(
    """
    **Relevance scale**

    - **0 — Unrelated:** Different or irrelevant pathological content.
    - **1 — Broadly related:** Similar organ, tissue, or general context.
    - **2 — Similar:** Related pathological feature, morphology, or finding.
    - **3 — Strongly relevant:** Closely matching pathological finding.
    """
)

for row_index in query_rows.index:
    candidate = df.loc[row_index]

    image_rank = candidate["image_rank"]
    text_rank = candidate["text_rank"]

    with st.container(border=True):
        image_col, detail_col = st.columns([1, 2])

        with image_col:
            st.markdown("### Candidate image")
            image_display(candidate["candidate_image_path"])

        with detail_col:
            st.markdown(
                f"**PathVQA candidate:** {candidate['candidate_image_id']}"
            )

            rank_col1, rank_col2 = st.columns(2)

            with rank_col1:
                st.metric(
                    "Image retrieval rank",
                    str(int(image_rank)) if image_rank != "" else "Not retrieved",
                )

                if image_rank != "":
                    st.caption(
                        f"Similarity: {float(candidate['image_similarity']):.4f}"
                    )

            with rank_col2:
                st.metric(
                    "Caption retrieval rank",
                    str(int(text_rank)) if text_rank != "" else "Not retrieved",
                )

                if text_rank != "":
                    st.caption(
                        f"Similarity: {float(candidate['text_similarity']):.4f}"
                    )

            with st.expander("View PathVQA candidate caption"):
                st.write(candidate["candidate_caption"])

            st.markdown("**Relevance assessment**")

            options = [
                "Not reviewed",
                "0",
                "1",
                "2",
                "3",
            ]

            current = str(candidate["relevance"])

            current_index = (
                options.index(current)
                if current in options
                else 0
            )

            selected = st.radio(
                "Relevance",
                options,
                index=current_index,
                horizontal=True,
                key=f"relevance_{row_index}",
                label_visibility="collapsed",
            )

            if selected != current:
                df.at[row_index, "relevance"] = (
                    "" if selected == "Not reviewed" else selected
                )
                save_data()
                st.toast("Relevance judgment saved")

            notes = st.text_input(
                "Reviewer notes",
                value=str(candidate["reviewer_notes"]),
                key=f"notes_{row_index}",
            )

            if notes != str(candidate["reviewer_notes"]):
                df.at[row_index, "reviewer_notes"] = notes
                save_data()
                st.toast("Notes saved")


st.divider()

previous_col, progress_col, next_col = st.columns([1, 2, 1])

with previous_col:
    if st.button(
        "Previous query",
        disabled=selected_position == 0,
        use_container_width=True,
    ):
        save_data()
        st.session_state.query_position = selected_position - 1
        st.rerun()

with progress_col:
    current_reviewed = int(
        df.loc[query_rows.index, "relevance"].apply(is_reviewed).sum()
    )

    st.metric(
        "Current query progress",
        f"{current_reviewed} / {len(query_rows)}",
    )

with next_col:
    if st.button(
        "Next query",
        disabled=selected_position == len(available_queries) - 1,
        use_container_width=True,
    ):
        save_data()
        st.session_state.query_position = selected_position + 1
        st.rerun()

st.divider()

if st.button("Export reviewed judgments", type="primary"):
    save_data()
    df.to_csv(EXPORT_PATH, index=False)
    st.success(f"Exported review data to: {EXPORT_PATH}")
