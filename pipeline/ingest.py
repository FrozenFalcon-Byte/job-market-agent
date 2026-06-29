"""
Fetches data_jobs dataset from HuggingFace API and ingests into ChromaDB.
Run once: python pipeline/ingest.py

Source: https://huggingface.co/datasets/lukebarousse/data_jobs
785K rows total; we fetch MAX_ROWS (default 30K) for practical ingestion time.
"""

import os
import sys
import io
import ast
import requests
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE_PATH = os.path.join(DATA_DIR, "raw", "data_jobs.parquet")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")
COLLECTION_NAME = "job_postings"

HF_PARQUET_URL = (
    "https://huggingface.co/datasets/lukebarousse/data_jobs"
    "/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
BATCH_SIZE = 500
MAX_ROWS = 30_000     # sample size to embed (full dataset is 785K)
EMBED_MODEL = "all-MiniLM-L6-v2"


def fetch_from_hf(max_rows: int) -> pd.DataFrame:
    """Download dataset parquet from HF Hub in one request, then sample."""
    if os.path.exists(CACHE_PATH):
        print(f"Loading cached dataset from {CACHE_PATH}...")
        return pd.read_parquet(CACHE_PATH)

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    print(f"Downloading dataset parquet from HuggingFace (~75MB)...")

    resp = requests.get(HF_PARQUET_URL, stream=True, timeout=120)
    resp.raise_for_status()

    total_size = int(resp.headers.get("content-length", 0))
    downloaded = 0
    chunks = []

    for chunk in resp.iter_content(chunk_size=1024 * 256):
        chunks.append(chunk)
        downloaded += len(chunk)
        if total_size:
            pct = downloaded / total_size * 100
            print(f"  Downloaded {downloaded/1e6:.1f}/{total_size/1e6:.1f} MB ({pct:.1f}%)", end="\r")

    print(f"\nDownload complete.")

    raw_bytes = b"".join(chunks)
    df = pd.read_parquet(io.BytesIO(raw_bytes))
    print(f"Full dataset: {len(df):,} rows")

    # Sample for embedding (keep all rows with salary data, random-sample the rest)
    with_salary = df[df["salary_year_avg"].notna()]
    without_salary = df[df["salary_year_avg"].isna()]
    n_remaining = max(0, max_rows - len(with_salary))
    sampled = pd.concat([
        with_salary,
        without_salary.sample(n=min(n_remaining, len(without_salary)), random_state=42),
    ]).reset_index(drop=True)

    print(f"Sampled {len(sampled):,} rows for embedding ({len(with_salary):,} with salary data).")
    sampled.to_parquet(CACHE_PATH, index=False)

    # Also save the full dataset for analysis queries
    full_path = CACHE_PATH.replace(".parquet", "_full.parquet")
    df.to_parquet(full_path, index=False)
    print(f"Full dataset cached to {full_path}")
    print(f"Sampled dataset cached to {CACHE_PATH}")
    return sampled


def build_doc_string(row: pd.Series) -> str:
    title = row.get("job_title", "") or ""
    company = row.get("company_name", "") or ""
    location = row.get("job_location", "") or ""
    schedule = row.get("job_schedule_type", "") or ""
    wfh = "Remote" if row.get("job_work_from_home") else "On-site"
    skills_raw = row.get("job_skills", "") or ""

    try:
        if isinstance(skills_raw, list):
            skills = ", ".join(str(s) for s in skills_raw)
        elif isinstance(skills_raw, str) and skills_raw.startswith("["):
            skills = ", ".join(ast.literal_eval(skills_raw))
        else:
            skills = ""
    except (ValueError, SyntaxError, TypeError):
        skills = ""

    parts = [f"{title} at {company} in {location}."]
    if skills:
        parts.append(f"Skills: {skills}.")
    if schedule:
        parts.append(f"{schedule}, {wfh}.")
    return " ".join(parts)


def build_metadata(row: pd.Series) -> dict:
    def safe(val, default=""):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return str(val)

    def safe_float(val):
        try:
            v = float(val)
            return 0.0 if pd.isna(v) else v
        except (TypeError, ValueError):
            return 0.0

    return {
        "title": safe(row.get("job_title_short")),
        "full_title": safe(row.get("job_title")),
        "company": safe(row.get("company_name")),
        "location": safe(row.get("job_location")),
        "country": safe(row.get("job_country")),
        "schedule": safe(row.get("job_schedule_type")),
        "remote": str(bool(row.get("job_work_from_home", False))),
        "posted_date": safe(row.get("job_posted_date")),
        "salary_year_avg": safe_float(row.get("salary_year_avg")),
        "salary_hour_avg": safe_float(row.get("salary_hour_avg")),
        "salary_rate": safe(row.get("salary_rate")),
    }


def ingest():
    df = fetch_from_hf(MAX_ROWS)
    df = df.reset_index(drop=True)
    print(f"Dataset shape: {df.shape}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0:
        print(f"ChromaDB already has {collection.count():,} documents. Skipping embedding.")
        print("Delete data/chroma_db/ to re-ingest.")
        return

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    total = len(df)
    ingested = 0

    for start in range(0, total, BATCH_SIZE):
        batch = df.iloc[start : start + BATCH_SIZE]
        docs = [build_doc_string(row) for _, row in batch.iterrows()]
        metadatas = [build_metadata(row) for _, row in batch.iterrows()]
        ids = [f"job_{start + i}" for i in range(len(batch))]

        embeddings = model.encode(docs, show_progress_bar=False).tolist()
        collection.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)

        ingested += len(batch)
        print(f"  Embedded & stored: {ingested:,}/{total:,} ({ingested/total*100:.1f}%)", end="\r")

    print(f"\nDone. {ingested:,} documents in ChromaDB at {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()
