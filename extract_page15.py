import os, json, pdfplumber, chromadb
from io import BytesIO
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

load_dotenv(".env")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# 1. Render PDF page 15 (0-indexed = 14) to PNG bytes
with pdfplumber.open("data/KLH_Document.pdf") as pdf:
    img = pdf.pages[14].to_image(resolution=200).original
buf = BytesIO()
img.save(buf, format="PNG")
png_bytes = buf.getvalue()

# 2. Extract both grading tables as Markdown via Gemini Vision
resp = client.models.generate_content(
    model=MODEL,
    contents=[
        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        "Transcribe ALL tables on this page (Absolute Grading and Relative Grading) verbatim into clean Markdown tables. Preserve every column, letter grade, grade point, percentage range, and formula exactly."
    ]
)
tables_md = resp.text.strip()
print("Extracted tables:\n", tables_md)

# 3. Append to blocks.json and ChromaDB
with open("blocks.json", "r", encoding="utf-8") as f:
    blocks = json.load(f)

new_id = f"b{len(blocks):03d}"
new_block = {
    "id": new_id,
    "section": "Grading Process",
    "page": 15,
    "text": f"[EXTRACTED IMAGE TABLES — Grading Process]\n{tables_md}",
    "is_table": True,
}
blocks.append(new_block)

with open("blocks.json", "w", encoding="utf-8") as f:
    json.dump(blocks, f, indent=2, ensure_ascii=False)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="klh_rules")

doc = f"Section: Grading Process (PDF Page 15)\n{new_block['text']}"
emb = embed_model.encode([doc]).tolist()
collection.add(
    documents=[doc],
    embeddings=emb,
    metadatas=[{"id": new_id, "section": "Grading Process", "page": 15}],
    ids=[new_id],
)
print(f"\nAdded {new_id} to blocks.json and ChromaDB.")
