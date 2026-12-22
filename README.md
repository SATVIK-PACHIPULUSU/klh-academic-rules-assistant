# KLH Academic Rules Assistant (GENesis AI 1.0)

A grounded RAG assistant for the **KLH Y25 B.Tech. AI & DS Academic Regulations** (`KLH_Document.pdf`, 28 pages) that answers plain-English questions with **section- and page-level verbatim citations** and refuses out-of-scope queries cleanly.

## Architecture
- **Ingestion (`ingest.py` + `extract_page15.py`):**
  - Parses structured text and tables using `pdfplumber` into 157 section-tagged blocks (`blocks.json`).
  - Uses a **Gemini Vision (`gemini-3.5-flash-lite`) fallback** to transcribe the image-embedded Absolute and Relative Grading tables on PDF page 15 verbatim into Markdown.
  - Embeds blocks with Sentence-Transformers (`all-MiniLM-L6-v2`) into persistent **ChromaDB**.
- **Hybrid Retrieval (`rag.py`):**
  - Combines dense vector search (ChromaDB) and sparse lexical search (`rank_bm25`) using **Reciprocal Rank Fusion (RRF)** to handle both semantic phrasing and exact numeric thresholds (e.g., `72%`, `60/40`, `10%`).
- **Grounded Generation & Verification (`rag.py`):**
  - Uses `gemini-3.5-flash-lite` with a strict Pydantic JSON schema (`answer`, `not_covered`, `sources`, `supported`) and code-verified verbatim quotes.
  - Explicitly refuses out-of-scope queries (e.g., hostel fees, mess menu) with `"This information is not available in the provided KLH Academic Regulations document."`
- **API (`main.py`):**
  - FastAPI backend exposing `GET /health` and `POST /ask` with CORS enabled for React/Vite frontend integration.

## Evaluation (`eval.py`)
- **Score:** **12/12 passed** across all 10 handout test queries plus 2 out-of-scope refusal checks.

## Running Locally
```bash
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
- Health check: `http://localhost:8000/health`
- Interactive docs: `http://localhost:8000/docs`
