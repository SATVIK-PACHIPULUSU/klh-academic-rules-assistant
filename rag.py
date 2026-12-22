import os
import re
import json
import time
import chromadb
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="klh_rules")

with open("blocks.json", "r", encoding="utf-8") as f:
    BLOCKS = {b["id"]: b for b in json.load(f)}

all_data = collection.get(include=["documents", "metadatas"])
corpus_docs = all_data["documents"]
corpus_ids = all_data["ids"]


def tokenize(text: str):
    return re.findall(r"\b[0-9x]+(?:-[0-9x]+)+\b|\d+(?:\.\d+)?%?|[a-z]+\+*", text.lower())


bm25 = BM25Okapi([tokenize(doc) for doc in corpus_docs])
llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class CitationRef(BaseModel):
    block_id: str
    quote: str


class LLMResponse(BaseModel):
    supported: bool
    answer: str
    not_covered: str
    citations: list[CitationRef]


SYSTEM_PROMPT = """You are the KLH Academic Rules Assistant.
Answer the student's question strictly using ONLY the provided numbered blocks from KLH_Document.pdf.

Rules:
1. Never use outside knowledge. Correct any false premise in the student's question.
2. If the question is partially outside the document, answer the supported part and list the unsupported part in `not_covered`.
3. If the document does not cover the question at all, set `supported` to false and set `answer` to:
   "This information is not available in the provided KLH Academic Regulations document."
4. For every fact you state, return the exact `block_id` and a short verbatim `quote` copied straight from that block."""


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def resolve_citations(citations: list[CitationRef]):
    verified = []
    seen = set()
    for c in citations:
        b = BLOCKS.get(c.block_id)
        if not b:
            continue
        q = norm(c.quote)
        if q and q in norm(b["text"]):
            key = (b["section"], b["page"], q[:40])
            if key not in seen:
                seen.add(key)
                verified.append({
                    "section": b["section"],
                    "page": b["page"],
                    "quote": c.quote,
                })
    return verified


def hybrid_retrieve(query: str, top_k_each: int = 20, final_k: int = 6):
    q_emb = embed_model.encode([query]).tolist()
    dense_ids = collection.query(query_embeddings=q_emb, n_results=top_k_each)["ids"][0]

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_top_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k_each]
    bm25_ids = [corpus_ids[i] for i in bm25_top_idx]

    rrf = {}
    for rank, doc_id in enumerate(dense_ids):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1 / (60 + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1 / (60 + rank + 1)

    top_ids = sorted(rrf.keys(), key=lambda x: rrf[x], reverse=True)[:final_k]
    return [BLOCKS[bid] for bid in top_ids if bid in BLOCKS]


def expand_to_full_sections(matched_blocks: list[dict], max_blocks: int = 18) -> list[dict]:
    target_sections = []
    for b in matched_blocks:
        if b["section"] not in target_sections:
            target_sections.append(b["section"])

    expanded = []
    seen_ids = set()
    for sec in target_sections:
        sec_blocks = [b for b in BLOCKS.values() if b["section"] == sec]
        sec_blocks.sort(key=lambda x: (x["page"], x["id"]))
        for b in sec_blocks:
            if b["id"] not in seen_ids:
                expanded.append(b)
                seen_ids.add(b["id"])
                if len(expanded) >= max_blocks:
                    return expanded
    return expanded


def answer_question(query: str):
    matched = hybrid_retrieve(query, final_k=6)
    retrieved = expand_to_full_sections(matched, max_blocks=18)

    context = "\n\n".join(
        f"[{b['id']}] Section: {b['section']} | PDF Page: {b['page']}\n{b['text']}"
        for b in retrieved
    )

    last_err = None
    for attempt in range(3):
        try:
            resp = llm_client.models.generate_content(
                model=MODEL_NAME,
                contents=f"{SYSTEM_PROMPT}\n\nRetrieved Blocks:\n{context}\n\nQuestion: {query}",
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=LLMResponse,
                ),
            )
            data = LLMResponse.model_validate_json(resp.text)
            sources = resolve_citations(data.citations)
            return {
                "answer": data.answer,
                "not_covered": data.not_covered,
                "sources": sources,
                "supported": data.supported,
            }
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))

    return {
        "answer": f"Temporarily unable to query the LLM ({last_err}). Please retry.",
        "not_covered": "",
        "sources": [],
        "supported": False,
    }
