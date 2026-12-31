import json
import os
import re
from functools import lru_cache

from src.utils.paths import ROOT

DOCS = json.loads((ROOT / "data/guidance.json").read_text())
BASE = "https://www.osha.gov/laws-regs/regulations/standardnumber/1910/"


@lru_cache(maxsize=1)
def vector_store():
    import faiss
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                  device="cpu", cache_folder=str(ROOT / "models"))
    vectors = encoder.encode([d["text"] for d in DOCS], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return encoder, index


def retrieve(query, semantic):
    tokens = set(re.findall("[a-z]+", query.lower()))
    eligible = {i for i, doc in enumerate(DOCS)
                if (not doc["scope"] or doc["scope"] in tokens)
                and any(t in tokens or t+"s" in tokens for t in doc["terms"])}
    mode = "Keyword"
    selected = sorted(eligible)
    if semantic and eligible:
        try:
            encoder, index = vector_store()
            scores, ids = index.search(encoder.encode([query], normalize_embeddings=True),
                                       len(DOCS))
            selected = [i for i, score in zip(ids[0], scores[0])
                        if i in eligible and score >= 0.30]
            mode = "MiniLM + FAISS"
        except Exception:
            mode = "Keyword (embedding search unavailable)"
    evidence = []
    for i in selected:
        doc = DOCS[i]
        evidence.append({"section": doc["section"], "text": doc["text"],
                         "url": BASE + doc["section"].split("(")[0]})
    return evidence, mode


def recommend(query, semantic=False, generate=False):
    evidence, mode = retrieve(query, semantic)
    report = {"retrieval": mode, "evidence": evidence, "generated": False}
    if not evidence:
        return dict(report, advice="Insufficient evidence. Request the equipment manual and qualified review.")
    advice = "Ask a qualified technician to review the cited inspection items against the equipment manual."
    if generate and os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            response = OpenAI(timeout=20, max_retries=0).chat.completions.create(
                model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
                messages=[{"role": "system", "content": (
                    "Summarize only the supplied inspection evidence for qualified review. "
                    "Cite section numbers. No diagnoses, scores, repair steps or clearance to operate.")},
                    {"role": "user", "content": json.dumps(evidence)}])
            result = response.choices[0].message.content
            if result:
                return dict(report, advice=result, generated=True)
        except Exception:
            advice = "Generation unavailable. " + advice
    return dict(report, advice=advice)
