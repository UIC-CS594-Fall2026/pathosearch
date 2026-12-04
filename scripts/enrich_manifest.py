"""Build data/manifest_v2.csv: cleaned PathVQA text + heuristic organ labels.

PathVQA: drop 'no'-answer decoy questions and yes/no restatements; keep the
facts (what the image shows / what is present / open-ended Q&A).
Organ: heuristic keyword match (NOT ground truth) -> organ_method records how.
Original text is kept in column raw_caption.  Row order is unchanged.
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
m = pd.read_csv(ROOT / "data" / "manifest.csv").fillna("")
qa = pd.read_csv(ROOT / "data" / "manifests" / "qa_pairs.csv").fillna("")
qa = qa[qa.split == "train"].copy()
qa["q"] = qa.question.str.lower().str.strip()
qa["a"] = qa.answer.str.lower().str.strip()

# Order matters: first match wins. (organ, regex)
ORGANS = [
    ("breast", r"\bbreast|mammary|ductal carcinoma|lobular carcinoma|lobular neoplasia"),
    ("lung", r"\blung|pulmonar|bronch|alveol|pleura|mesotheliom"),
    ("liver", r"\bliver|hepat|cholangio|bile duct|biliary|gallbladder"),
    ("gastrointestinal", r"gastr|stomach|colon|colorectal|rectal|rectum|intestin|bowel|ileum|ileal|duoden|esophag|oesophag|appendi|crohn|ulcerative colitis|polyp|barrett"),
    ("pancreas", r"pancrea"),
    ("kidney", r"kidney|renal|glomerul|nephr|wilms"),
    ("urinary bladder", r"bladder|urothel|ureter"),
    ("prostate/male genital", r"prostat|testis|testic|seminoma|penis|penile"),
    ("female reproductive", r"uter|cervi[cx]|cervical|ovar|endometri|vagin|vulva|fallopian|placenta|leiomyoma|female reproductive"),
    ("endocrine", r"thyroid|adrenal|pituitar|parathyroid|endocrine|neuroblastoma|pheochromocytoma"),
    ("brain/CNS", r"brain|glioma|glioblastoma|astrocyt|meningi|cerebr|cerebell|neuro(?!blastoma|endocrine)|spinal|oligodendro|medulloblastoma|ependym"),
    ("skin", r"\bskin|melanom|cutaneous|dermis|dermal|epidermis|basal cell|keratinocyt|squamous cell carcinoma of the skin"),
    ("head and neck", r"oral|tongue|larynx|laryn|salivary|parotid|pharyn|nasopharyn|oropharyn|head and neck|tonsil"),
    ("lymphoid/blood", r"lymph|hodgkin|leuk[ae]mia|myeloma|bone marrow|spleen|splenic|thymus|thymic"),
    ("bone/soft tissue", r"\bbone|osteo|chondro|sarcoma|cartilage|synovi|muscle|rhabdomyo|lipoma|liposarcoma|adipos|fat\b"),
    ("cardiovascular", r"heart|cardi|myocard|aort|arter|vascul|atheroscl|endocard|angio"),
    ("eye", r"\beye|retina|ocular|optic|uvea|cornea"),
]
ORG_RE = [(o, re.compile(r"\b(?:" + r.replace(r"\b", "") + ")", re.I)) for o, r in ORGANS]
SYSTEM_MAP = {  # PathVQA's own 'where does this belong to?' answers
    "gastrointestinal system": "gastrointestinal",
    "endocrine system": "endocrine",
    "female reproductive system": "female reproductive",
}

def label(text):
    hits = [(o, len(rx.findall(text))) for o, rx in ORG_RE]
    hits = [h for h in hits if h[1]]
    return max(hits, key=lambda h: h[1])[0] if hits else ""

def clean_group(g):
    facts, seen = [], set()
    for q, a in zip(g.q, g.a):
        if a in ("yes", "no", ""):
            continue
        if q.startswith("what does this image show"):
            s = f"shows {a}"
        elif q in ("what is present?", "what is present"):
            s = a
        elif q.startswith("where does this belong"):
            s = f"belongs to {a}"
        else:
            s = f"{q.rstrip('?')}: {a}"
        if s not in seen:
            seen.add(s); facts.append(s)
    if not facts:  # only yes/no answers: keep the statements that were confirmed
        for q, a in zip(g.q, g.a):
            if a == "yes":
                s = q.rstrip("?")
                if s not in seen:
                    seen.add(s); facts.append(s)
    if not facts:  # only 'no' answers (false statements): nothing usable
        return "unlabeled pathology image"
    out = []
    for f in facts[:3]:  # later facts are mostly reversed restatements
        if out and len(" ; ".join(out + [f])) > 280:
            break
        out.append(f)
    return "; ".join(out)

clean = {str(i): clean_group(g) for i, g in qa.groupby("image_id")}
sysl = {str(i): SYSTEM_MAP.get(g[g.q.str.startswith("where does this belong")].a.iloc[0], "")
        for i, g in qa.groupby("image_id") if g.q.str.startswith("where does this belong").any()}

m["raw_caption"] = m["caption"]
organs, methods = [], []
for r in m.itertuples():
    if r.source == "PathVQA":
        iid = str(r.image_id)
        txt = clean.get(iid, "")
        if txt:
            m.at[r.Index, "caption"] = txt
        o, how = (sysl.get(iid, ""), "pathvqa_system_label")
        if not o:
            o, how = label(m.at[r.Index, "caption"]), "keyword"
    else:
        o, how = label(r.caption), "keyword"
    organs.append(o); methods.append(how if o else "")
m["organ"], m["organ_method"] = organs, methods

out = ROOT / "data" / "manifest_v2.csv"
m.to_csv(out, index=False)
print("wrote", out)
print(m.groupby("source").organ.apply(lambda s: f"labeled {(s!='').mean():.1%}"))
print(m[m.organ != ""].groupby(["source", "organ"]).size().unstack(0).fillna(0).astype(int))
pv = m[m.source == "PathVQA"]
print("PathVQA text chars: before", pv.raw_caption.str.len().mean().round(), "after", pv.caption.str.len().mean().round())
