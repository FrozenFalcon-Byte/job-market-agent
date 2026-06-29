import os
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_core.tools import tool

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")
COLLECTION_NAME = "job_postings"
EMBED_MODEL = "all-MiniLM-L6-v2"

_client = None
_collection = None
_model = None


def _get_collection():
    global _client, _collection, _model
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _client.get_or_create_collection(COLLECTION_NAME)
        _model = SentenceTransformer(EMBED_MODEL)
    return _collection, _model


@tool
def rag_search(query: str) -> str:
    """Search the local database of ~33,000 LinkedIn job postings from 2023-2024.
    Use for questions about specific skills, job titles, companies, salaries, locations, or work types.
    Returns relevant job posting snippets with salary and location info."""
    collection, model = _get_collection()

    if collection.count() == 0:
        return "ERROR: ChromaDB is empty. Run `python pipeline/ingest.py` to fetch and embed the dataset."

    embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=embedding,
        n_results=10,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return "No relevant job postings found for this query."

    lines = [f"Found {len(docs)} relevant job postings:\n"]
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), 1):
        salary_min = meta.get("min_salary", 0)
        salary_max = meta.get("max_salary", 0)
        pay_period = meta.get("pay_period", "")

        salary_str = ""
        if salary_min or salary_max:
            if pay_period.lower() in ("yearly", "annual", "year"):
                salary_str = f"  Salary: ${salary_min:,.0f}–${salary_max:,.0f}/yr"
            else:
                salary_str = f"  Salary: ${salary_min:,.0f}–${salary_max:,.0f} ({pay_period})"

        excerpt = doc[:300].replace("\n", " ")
        lines.append(
            f"{i}. **{meta.get('title', 'N/A')}** at {meta.get('company', 'N/A')}\n"
            f"   Location: {meta.get('location', 'N/A')} | Type: {meta.get('work_type', 'N/A')}"
            f"{salary_str}\n"
            f"   {excerpt}...\n"
        )

    return "\n".join(lines)
