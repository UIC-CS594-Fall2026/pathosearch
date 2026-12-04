import html
import os

import requests
import streamlit as st


API = os.getenv("PATHO_API", "http://localhost:8000")

# Match cutoffs shown on the confidence strip (mirror pathosearch/config.py).
IMAGE_MATCH, IMAGE_WEAK, TEXT_CUTOFF = 0.90, 0.85, 0.65

INK, HEMA, EOSIN = "#1F1D33", "#4B3F8F", "#E58BA5"
GOOD, WEAK, NONE = "#2F8F83", "#C98A1B", "#B8455F"

EXAMPLES = [
    "Signet ring cells in gastric tissue",
    "Glomerulosclerosis in kidney",
    "Invasive ductal carcinoma of the breast",
]

st.set_page_config(page_title="PathoSearch", page_icon="🔬", layout="wide")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,600&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Figtree', system-ui, sans-serif; }}
.block-container {{ max-width: 1080px; padding-top: 2.2rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid #DDD9EA; }}

.ps-title {{ font-family: 'Newsreader', Georgia, serif; font-weight: 600;
  font-size: 2.6rem; line-height: 1.1; color: {INK}; margin: 0; letter-spacing: -0.01em; }}
.ps-swatch {{ display: flex; gap: 0; margin: .55rem 0 .7rem; }}
.ps-swatch i {{ display: block; height: 5px; width: 44px; }}
.ps-sub {{ color: #55526E; font-size: 1.02rem; margin: 0 0 1rem; max-width: 62ch; }}
.ps-note {{ border-left: 3px solid {EOSIN}; background: #FFFFFF; padding: .55rem .85rem;
  font-size: .88rem; color: #4A4763; margin-bottom: 1.4rem; max-width: 70ch; }}
.ps-h {{ font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 1.45rem;
  color: {INK}; margin: 1.6rem 0 .5rem; }}

.ps-pill {{ display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .8rem;
  font-weight: 600; background: #E4E0F2; color: {HEMA}; margin-right: .4rem; }}
.ps-meta {{ color: #6A6783; font-size: .86rem; }}

.ps-conf {{ background: #FFFFFF; border: 1px solid #DDD9EA; border-radius: 10px;
  padding: .9rem 1.1rem 1rem; margin: .8rem 0 .4rem; }}
.ps-conf-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: .7rem; }}
.ps-conf-state {{ font-weight: 600; font-size: 1.02rem; }}
.ps-conf-num {{ font-variant-numeric: tabular-nums; color: #55526E; font-size: .9rem; }}
.ps-bar {{ position: relative; height: 10px; border-radius: 5px; overflow: visible; display: flex; }}
.ps-bar .z {{ height: 100%; }}
.ps-mark {{ position: absolute; top: -5px; width: 4px; height: 20px; background: {INK}; border-radius: 2px;
  transform: translateX(-2px); }}
.ps-ticks {{ position: relative; height: 1.2rem; margin-top: .35rem; font-size: .74rem; color: #6A6783; }}
.ps-ticks span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
.ps-conf-why {{ font-size: .86rem; color: #55526E; margin-top: .55rem; }}

.ps-desc {{ background: #FFFFFF; border: 1px solid #DDD9EA; border-radius: 10px; padding: .9rem 1.1rem;
  line-height: 1.55; font-size: .95rem; }}

.ps-cap {{ font-weight: 600; font-size: 1rem; line-height: 1.4; color: {INK}; margin: 0 0 .35rem; }}
.ps-chip {{ display: inline-block; padding: .08rem .5rem; margin: 0 .35rem .3rem 0; border-radius: 6px;
  font-size: .78rem; background: #EDEBF4; color: #3E3A63; }}
.ps-chip.muted {{ background: #F1F0F5; color: #7C7994; }}
.ps-sim {{ display: flex; align-items: center; gap: .6rem; margin: .45rem 0 .25rem; }}
.ps-sim .track {{ flex: 1; height: 6px; border-radius: 3px; background: #E7E4F1; max-width: 260px; }}
.ps-sim .fill {{ height: 100%; border-radius: 3px; background: {HEMA}; }}
.ps-sim .val {{ font-variant-numeric: tabular-nums; font-size: .86rem; font-weight: 600; color: {INK}; }}
.ps-detail {{ font-size: .8rem; color: #7C7994; line-height: 1.5; }}
.ps-rank {{ font-family: 'Newsreader', Georgia, serif; font-size: 1.3rem; color: {HEMA}; }}
</style>
""",
    unsafe_allow_html=True,
)


def esc(value):
    return html.escape(str(value))


def confidence_strip(label, color, value, lo, hi, cuts, why):
    """Scale with zones. cuts: ascending [(value, tick label)]; zones tinted by state."""
    span = hi - lo

    def pos(x):
        return max(0.0, min(100.0, (x - lo) / span * 100))

    bounds = [lo] + [c[0] for c in cuts] + [hi]
    tints = [NONE, WEAK, GOOD] if len(cuts) == 2 else [NONE, GOOD]
    zones = "".join(
        f'<div class="z" style="width:{pos(bounds[i + 1]) - pos(bounds[i]):.2f}%;'
        f'background:{tints[i]};opacity:.35"></div>'
        for i in range(len(bounds) - 1)
    )
    ticks = "".join(
        f'<span style="left:{pos(v):.2f}%">{esc(t)}</span>' for v, t in cuts
    )
    st.markdown(
        f"""
<div class="ps-conf">
  <div class="ps-conf-top">
    <span class="ps-conf-state" style="color:{color}">{esc(label)}</span>
    <span class="ps-conf-num">top similarity {value:.3f}</span>
  </div>
  <div class="ps-bar">{zones}<div class="ps-mark" style="left:{pos(value):.2f}%"></div></div>
  <div class="ps-ticks">{ticks}</div>
  <div class="ps-conf-why">{esc(why)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def short(text, limit=300):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def set_example(text):
    st.session_state["query"] = text


# ---------------------------------------------------------------- header
st.markdown(
    f"""
<h1 class="ps-title">PathoSearch</h1>
<div class="ps-swatch"><i style="background:{HEMA}"></i><i style="background:{EOSIN}"></i></div>
<p class="ps-sub">Find similar pathology reference cases from the ARCH and PathVQA collections,
by uploading an image, describing what you see, or both.</p>
<div class="ps-note">Research prototype. It retrieves similar reference cases and does not
diagnose. Do not use it for clinical decisions.</div>
""",
    unsafe_allow_html=True,
)

try:
    response = requests.get(f"{API}/facets", timeout=10)
    response.raise_for_status()
    facets = response.json()
except requests.RequestException:
    st.error(
        "Can't reach the search service. Start the backend (uvicorn "
        "pathosearch.api:app) and reload this page."
    )
    st.stop()


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("**Filters**")
    organ = st.selectbox("Organ", ["All"] + facets["organs"])
    source = st.selectbox("Source", ["All"] + facets["sources"])
    top_k = st.slider("Results to show", 1, 20, 8)

    st.markdown("**Combining image and text**")
    fusion_strategy = st.selectbox(
        "Ranking method",
        options=["weighted", "rrf", "rrf_rerank"],
        format_func=lambda v: {
            "weighted": "Weighted similarity",
            "rrf": "Reciprocal rank fusion",
            "rrf_rerank": "Rank fusion, then re-score",
        }[v],
    )
    image_weight = st.slider(
        "Weight on the image",
        0, 100, 50, step=5,
        help="The rest goes to the text. Used only when you give both.",
    ) / 100.0
    st.caption(f"Image {image_weight:.0%} · Text {1 - image_weight:.0%}")

    st.markdown("**Summary**")
    generate = st.checkbox("Summarize the matching captions", value=True)


# ---------------------------------------------------------------- inputs
left, right = st.columns(2, gap="large")

with left:
    uploaded_image = st.file_uploader(
        "Image",
        type=["png", "jpg", "jpeg", "webp", "tif", "tiff"],
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Your image", use_container_width=True)

with right:
    text_query = st.text_area(
        "Description",
        key="query",
        placeholder="Signet ring cells in gastric tissue",
        height=130,
    )
    st.caption("Try an example")
    for i, example in enumerate(EXAMPLES):
        st.button(example, key=f"ex{i}", on_click=set_example, args=(example,))

has_image = uploaded_image is not None
has_text = bool(text_query.strip())
expected_mode = (
    "hybrid" if has_image and has_text
    else "image" if has_image
    else "text" if has_text
    else "none"
)

mode_text = {
    "none": "Add an image, a description, or both.",
    "image": "Searching by image.",
    "text": "Searching by description.",
    "hybrid": "Searching by image and description.",
}[expected_mode]
st.caption(mode_text)

go = st.button("Search", type="primary", use_container_width=True)


# --------------------------------------------------------------- results
if go:
    if expected_mode == "none":
        st.warning("Upload an image or enter a description to search.")
        st.stop()

    data = {
        "text": text_query.strip(),
        "organ": "" if organ == "All" else organ,
        "source": "" if source == "All" else source,
        "top_k": top_k,
        "generate": str(generate).lower(),
        "fusion_strategy": fusion_strategy,
        "image_weight": str(image_weight),
    }
    files = None
    if uploaded_image is not None:
        files = {
            "image": (
                uploaded_image.name,
                uploaded_image.getvalue(),
                uploaded_image.type or "application/octet-stream",
            )
        }

    try:
        with st.spinner("Searching reference cases..."):
            response = requests.post(
                f"{API}/search", data=data, files=files, timeout=180
            )
            response.raise_for_status()
            result = response.json()
    except requests.HTTPError as exc:
        detail = ""
        try:
            detail = response.json().get("detail", "")
        except ValueError:
            pass
        st.error(f"The search failed: {detail or exc}")
        st.stop()
    except requests.RequestException as exc:
        st.error(f"Can't reach the search service: {exc}")
        st.stop()

    mode = result.get("mode", "unknown")
    if mode != expected_mode:
        st.error(
            f"The service ran a {mode} search but you asked for "
            f"{expected_mode}. Reload and try again."
        )
        st.stop()

    assessment = result["assessment"]
    top = assessment.get("top_score")
    relaxed = "yes" if result["relaxed"] else "no"

    st.markdown('<div class="ps-h">Results</div>', unsafe_allow_html=True)
    st.markdown(
        f'<span class="ps-pill">{esc(mode)}</span>'
        f'<span class="ps-meta">{result["attempts"]} attempt(s) · '
        f"filters relaxed: {relaxed} · ranking: {esc(result['fusion_strategy'])}</span>",
        unsafe_allow_html=True,
    )

    if result["relaxed"]:
        st.info(
            "Nothing matched your organ or source filter well enough, so "
            "the filter was removed for this search. Results may be from "
            "other organs."
        )

    # ---- confidence strip
    if top is None:
        st.warning("No matching reference cases were found.")
    elif mode in ("image", "hybrid"):
        tier = assessment.get("tier")
        if mode == "image" and tier is None:
            tier = (
                "match" if top >= IMAGE_MATCH
                else "weak" if top >= IMAGE_WEAK
                else "none"
            )
        if mode == "hybrid":
            tier = (
                "match" if top >= IMAGE_MATCH
                else "weak" if top >= IMAGE_WEAK
                else "none"
            )
            if assessment["accepted"] and tier == "none":
                tier = "weak"
        label, color, why = {
            "match": (
                "Close match", GOOD,
                "The nearest reference image is very similar to yours.",
            ),
            "weak": (
                "Weak match", WEAK,
                "The nearest images are only loosely similar. Treat them as leads, not matches.",
            ),
            "none": (
                "No close match", NONE,
                "The library has nothing close. These are the nearest images, not matches.",
            ),
        }[tier]
        confidence_strip(
            label, color, top, 0.75, 1.0,
            [(IMAGE_WEAK, "weak 0.85"), (IMAGE_MATCH, "match 0.90")], why,
        )
    else:
        ok = assessment["accepted"]
        confidence_strip(
            "Good match" if ok else "Low confidence",
            GOOD if ok else NONE, top, 0.4, 0.95,
            [(TEXT_CUTOFF, "cutoff 0.65")],
            "The best caption is close to your description."
            if ok else
            "No caption is close to your description. Try different wording.",
        )

    # ---- summary
    description = result.get("description", {})
    if description.get("description"):
        st.markdown('<div class="ps-h">Summary of matching captions</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="ps-desc">{esc(description["description"])}</div>',
            unsafe_allow_html=True,
        )
        if description.get("method") != "extractive":
            st.caption(f"Method: {description.get('method', 'unknown')}")
        refs = description.get("references", [])
        if refs:
            with st.expander("Source captions"):
                for ref in refs:
                    st.markdown(f"**{ref.get('id', '')}** ({ref.get('source', '')})")
                    st.write(ref.get("caption", ""))

    # ---- reference cards
    st.markdown('<div class="ps-h">Reference cases</div>', unsafe_allow_html=True)
    items = result.get("results", [])
    if not items:
        st.info("No reference cases to show. Remove a filter or change the query.")

    lo, hi = (0.75, 1.0) if mode == "image" else (0.3, 1.0) if mode == "text" else (0.0, 1.0)

    for rank, item in enumerate(items, start=1):
        with st.container(border=True):
            image_col, body_col = st.columns([1, 3], gap="medium")
            with image_col:
                st.image(f"{API}/image/{item['id']}", use_container_width=True)
            with body_col:
                organ_label = item.get("organ") or "organ not labeled"
                if item.get("organ") and item.get("organ_method") == "predicted":
                    organ_label += " (predicted)"
                chip_class = "ps-chip muted" if not item.get("organ") else "ps-chip"
                value = item["score"]
                width = max(0.0, min(100.0, (value - lo) / (hi - lo) * 100))
                name = "Match score" if mode != "image" else "Image similarity"

                details = []
                if mode == "text":
                    image_sim = item.get(
                        "adapted_text_to_image",
                        item.get("text_to_image_similarity", 0),
                    )
                    details.append(
                        f"Caption similarity {item.get('text_to_text_similarity', 0):.3f}"
                        f" · Image similarity {image_sim:.3f}"
                    )
                if mode == "hybrid":
                    details.append(
                        f"Image {item.get('image_to_image_similarity', 0):.3f}"
                        f" · Caption {item.get('text_to_text_similarity', 0):.3f}"
                    )
                if mode in ("text", "hybrid") and item.get("lexical_coverage"):
                    details.append(
                        f"Query words found: {item['lexical_coverage']:.0%}"
                    )

                st.markdown(
                    f'<div class="ps-cap"><span class="ps-rank">{rank}</span>&nbsp; '
                    f"{esc(short(item.get('caption') or 'Untitled reference'))}</div>"
                    f'<span class="{chip_class}">{esc(organ_label)}</span>'
                    f'<span class="ps-chip">{esc(item.get("source", "unknown source"))}</span>'
                    f'<div class="ps-sim"><span class="ps-meta">{name}</span>'
                    f'<div class="track"><div class="fill" style="width:{width:.1f}%"></div></div>'
                    f'<span class="val">{value:.3f}</span></div>'
                    + "".join(f'<div class="ps-detail">{esc(d)}</div>' for d in details),
                    unsafe_allow_html=True,
                )
