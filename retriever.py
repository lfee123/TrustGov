"""
TrustGov AI - FAISS Retriever
Handles PDF loading, chunking, embedding, FAISS index build & search.
"""
import os
import json
import numpy as np
from typing import List, Dict, Any, Optional

from utils import (
    DATA_DIR, VECTORSTORE_DIR, FAISS_INDEX_PATH, METADATA_PATH,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    ensure_directories, get_pdf_files, clean_text,
    extract_version_from_text, extract_scheme_name_from_text
)
from sample_data import SAMPLE_SCHEME_DATA


def load_embedding_model():
    """Load the sentence-transformer model."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks using paragraph-aware splitting."""
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = (current_chunk + "\n\n" + para).strip()
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(para) > chunk_size:
                words = para.split()
                current_chunk = ""
                for word in words:
                    if len(current_chunk) + len(word) + 1 <= chunk_size:
                        current_chunk = (current_chunk + " " + word).strip()
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = word
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    # Add overlap
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_text = chunks[i - 1]
            overlap_text = prev_text[-overlap:] if len(prev_text) > overlap else prev_text
            overlapped.append(overlap_text + " " + chunks[i])
        chunks = overlapped

    return [c.strip() for c in chunks if c.strip()]


def load_pdfs_from_directory() -> List[Dict[str, Any]]:
    """Load and parse all PDFs from the data directory."""
    from PyPDF2 import PdfReader

    documents = []
    pdf_files = get_pdf_files()

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            full_text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n\n"

            if full_text.strip():
                filename = os.path.basename(pdf_path)
                version = extract_version_from_text(full_text) or "1.0"
                scheme_name = extract_scheme_name_from_text(full_text) or filename.replace('.pdf', '')

                documents.append({
                    "text": clean_text(full_text),
                    "metadata": {
                        "source": filename,
                        "scheme": scheme_name,
                        "version": version,
                        "state": "all_india",
                        "type": "pdf",
                    }
                })
        except Exception as e:
            print(f"[WARN] Could not load {pdf_path}: {e}")

    return documents


def load_sample_schemes() -> List[Dict[str, Any]]:
    """Load built-in sample scheme data as documents."""
    documents = []
    for scheme_id, data in SAMPLE_SCHEME_DATA.items():
        documents.append({
            "text": data["content"],
            "metadata": {
                "source": f"{scheme_id}_builtin.txt",
                "scheme": data["title"],
                "version": data["version"],
                "state": data["state"],
                "type": "builtin",
            }
        })
    return documents


def build_index(model=None, force_rebuild: bool = False) -> Dict[str, Any]:
    """Build or load the FAISS index from PDFs + built-in data."""
    import faiss

    ensure_directories()

    # Check if index already exists
    if not force_rebuild and os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
        return load_index(model)

    if model is None:
        model = load_embedding_model()

    # Load documents: PDFs + built-in samples
    all_docs = load_sample_schemes()
    pdf_docs = load_pdfs_from_directory()
    all_docs.extend(pdf_docs)

    if not all_docs:
        return {"index": None, "chunks": [], "metadata_list": [], "model": model}

    # Chunk all documents
    all_chunks = []
    all_metadata = []

    for doc in all_docs:
        text_chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(text_chunks):
            all_chunks.append(chunk)
            meta = dict(doc["metadata"])
            meta["chunk_id"] = i
            meta["total_chunks"] = len(text_chunks)
            all_metadata.append(meta)

    # Encode
    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype('float32')

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product after normalization = cosine similarity
    index.add(embeddings)

    # Save
    faiss.write_index(index, FAISS_INDEX_PATH)
    save_data = {
        "chunks": all_chunks,
        "metadata": all_metadata,
    }
    with open(METADATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    return {
        "index": index,
        "chunks": all_chunks,
        "metadata_list": all_metadata,
        "model": model,
    }


def load_index(model=None):
    """Load existing FAISS index from disk."""
    import faiss

    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(METADATA_PATH):
        return build_index(model, force_rebuild=True)

    if model is None:
        model = load_embedding_model()

    index = faiss.read_index(FAISS_INDEX_PATH)

    with open(METADATA_PATH, 'r', encoding='utf-8') as f:
        save_data = json.load(f)

    return {
        "index": index,
        "chunks": save_data["chunks"],
        "metadata_list": save_data["metadata"],
        "model": model,
    }


def search(query: str, index_data: Dict, top_k: int = 5) -> List[Dict[str, Any]]:
    """Search the FAISS index and return top-k results with scores."""
    import faiss

    if index_data["index"] is None or not index_data["chunks"]:
        return []

    model = index_data["model"]
    query_embedding = model.encode([query], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(query_embedding)

    scores, indices = index_data["index"].search(query_embedding, min(top_k, len(index_data["chunks"])))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append({
            "text": index_data["chunks"][idx],
            "score": float(score),
            "metadata": index_data["metadata_list"][idx],
        })

    return results


def add_pdf_to_index(pdf_path: str, index_data: Dict) -> Dict:
    """Add a new PDF to existing index."""
    import faiss
    from PyPDF2 import PdfReader

    model = index_data["model"]

    try:
        reader = PdfReader(pdf_path)
        full_text = ""
        for page in reader.pages:
            pt = page.extract_text()
            if pt:
                full_text += pt + "\n\n"
    except Exception as e:
        print(f"[ERROR] Failed to read PDF: {e}")
        return index_data

    if not full_text.strip():
        return index_data

    filename = os.path.basename(pdf_path)
    version = extract_version_from_text(full_text) or "1.0"
    scheme_name = extract_scheme_name_from_text(full_text) or filename.replace('.pdf', '')

    text_chunks = chunk_text(clean_text(full_text))

    new_chunks = []
    new_metadata = []
    for i, chunk in enumerate(text_chunks):
        new_chunks.append(chunk)
        new_metadata.append({
            "source": filename,
            "scheme": scheme_name,
            "version": version,
            "state": "all_india",
            "type": "pdf",
            "chunk_id": i,
            "total_chunks": len(text_chunks),
        })

    if not new_chunks:
        return index_data

    embeddings = model.encode(new_chunks, convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(embeddings)

    index_data["index"].add(embeddings)
    index_data["chunks"].extend(new_chunks)
    index_data["metadata_list"].extend(new_metadata)

    # Save updated index
    faiss.write_index(index_data["index"], FAISS_INDEX_PATH)
    save_data = {"chunks": index_data["chunks"], "metadata": index_data["metadata_list"]}
    with open(METADATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    return index_data
