"""Build the vector index: one document per PDF page.

Run: python ingest.py   (writes storage/, keeps storage/documents.json)

Per-page documents keep short pages (like a report cover with the ABN) as
their own small chunks instead of merging them into a large neighbour, and
give every chunk a page_label for citations.
"""
import os
from pathlib import Path

from make_manifest import COMPANY_FILES

DATA_DIR = "data"
PERSIST_DIR = "storage"
_FILE_TO_COMPANY = {f: c for c, f in COMPANY_FILES.items()}


def company_for(file_name):
    return _FILE_TO_COMPANY.get(file_name, Path(file_name).stem)


def build_page_documents(file_name, page_texts):
    """Pure: [(text, metadata)] for each non-empty page, page_label is 1-based."""
    company = company_for(file_name)
    out = []
    for number, text in enumerate(page_texts, start=1):
        if not text or not text.strip():
            continue
        out.append((text, {
            "file_name": file_name,
            "page_label": str(number),
            "company": company,
        }))
    return out


def main():
    import pymupdf
    import torch
    from llama_index.core import Document, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    documents = []
    print("Extracting text page by page with PyMuPDF...")
    for filename in sorted(os.listdir(DATA_DIR)):
        if not filename.endswith(".pdf"):
            continue
        with pymupdf.open(os.path.join(DATA_DIR, filename)) as pdf:
            pages = build_page_documents(filename, [p.get_text() for p in pdf])
        documents += [Document(text=t, metadata=m) for t, m in pages]
        print(f"  {filename}: {len(pages)} pages with text")
    print(f"Total page documents: {len(documents)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding on {device}...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5", device=device)
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    print(f"Chunks (nodes) in index: {len(index.docstore.docs)}")

    index.storage_context.persist(PERSIST_DIR)
    print(f"Saved index to {PERSIST_DIR}/")


if __name__ == "__main__":
    main()
