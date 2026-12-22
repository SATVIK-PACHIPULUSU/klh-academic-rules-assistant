import re
import json
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/KLH_Document.pdf"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "klh_rules"
BLOCKS_PATH = "blocks.json"

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=CHROMA_DIR)

try:
    client.delete_collection(name=COLLECTION_NAME)
except Exception:
    pass
collection = client.create_collection(name=COLLECTION_NAME)


def table_to_markdown(table):
    if not table or len(table) < 2 or len(table[0]) < 2:
        return ""
    rows = []
    for row in table:
        clean = [str(cell or "").replace("\n", " ").strip() for cell in row]
        rows.append("| " + " | ".join(clean) + " |")
    sep = "| " + " | ".join(["---"] * len(table[0])) + " |"
    rows.insert(1, sep)
    return "\n".join(rows)


def is_heading(line: str) -> bool:
    s = line.strip()
    if len(s) < 4 or len(s) > 70:
        return False
    if s.endswith(".") or s.endswith(",") or "|" in s:
        return False
    if re.match(r"^(Koneru Lakshmaiah|Y25:|\d+$)", s):
        return False
    words = s.split()
    return 1 <= len(words) <= 8 and s[0].isupper()


def ingest():
    blocks = []
    current_section = "General / Program Overview"

    with pdfplumber.open(PDF_PATH) as pdf:
        for i, page in enumerate(pdf.pages):
            pdf_page = i + 1

            # Always extract full page text so nested/borderless tables are never dropped
            raw_text = page.extract_text() or ""
            lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
            buffer = []

            def flush(text_chunk: str, is_table: bool = False):
                if len(text_chunk.strip()) < 30:
                    return
                block_id = f"b{len(blocks):03d}"
                blocks.append({
                    "id": block_id,
                    "section": current_section,
                    "page": pdf_page,
                    "text": text_chunk.strip(),
                    "is_table": is_table,
                })

            for line in lines:
                if is_heading(line) and not line.startswith("•"):
                    if buffer:
                        flush("\n".join(buffer))
                        buffer = []
                    current_section = line
                else:
                    buffer.append(line)
                    if sum(len(x) for x in buffer) > 900:
                        flush("\n".join(buffer))
                        buffer = []
            if buffer:
                flush("\n".join(buffer))

            # Append clean Markdown ONLY for real multi-column tables (>= 2 columns)
            for t in page.find_tables():
                extracted = t.extract()
                md = table_to_markdown(extracted)
                if md:
                    flush(f"[TABLE — {current_section}]\n{md}", is_table=True)

    with open(BLOCKS_PATH, "w", encoding="utf-8") as f:
        json.dump(blocks, f, indent=2, ensure_ascii=False)

    docs = [f"Section: {b['section']} (PDF Page {b['page']})\n{b['text']}" for b in blocks]
    metas = [{"id": b["id"], "section": b["section"], "page": b["page"]} for b in blocks]
    ids = [b["id"] for b in blocks]

    embeddings = embed_model.encode(docs).tolist()
    collection.add(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
    print(f"Cleanly indexed {len(blocks)} section-tagged blocks into ChromaDB and {BLOCKS_PATH}.")


if __name__ == "__main__":
    ingest()
