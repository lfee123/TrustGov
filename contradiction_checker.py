"""
TrustGov AI - Contradiction / Hallucination Checker
Uses cosine similarity between generated response and source chunks to detect hallucination.
"""
import numpy as np
from typing import List, Dict, Any, Tuple


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def check_contradiction(
    response_text: str,
    source_chunks: List[Dict[str, Any]],
    model
) -> Dict[str, Any]:
    """
    Check if the generated response contradicts or deviates from source chunks.

    Returns:
        Dict with:
        - contradiction_score: 0.0 (no contradiction) to 1.0 (high contradiction)
        - similarity_scores: per-chunk similarity
        - max_similarity: best match score
        - avg_similarity: average match across chunks
        - assessment: human-readable assessment
    """
    if not source_chunks or not response_text.strip():
        return {
            "contradiction_score": 0.5,
            "similarity_scores": [],
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "assessment": "⚠️ Insufficient data for contradiction check",
        }

    # Encode response
    response_embedding = model.encode([response_text], convert_to_numpy=True).astype('float32')

    # Encode each source chunk
    chunk_texts = [c.get("text", "") for c in source_chunks if c.get("text", "").strip()]
    if not chunk_texts:
        return {
            "contradiction_score": 0.5,
            "similarity_scores": [],
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "assessment": "⚠️ No valid source chunks for comparison",
        }

    chunk_embeddings = model.encode(chunk_texts, convert_to_numpy=True).astype('float32')

    # Compute similarities
    similarities = []
    for chunk_emb in chunk_embeddings:
        sim = compute_cosine_similarity(response_embedding[0], chunk_emb)
        similarities.append(sim)

    max_sim = max(similarities)
    avg_sim = sum(similarities) / len(similarities)

    # Contradiction score: inverse of how well the response matches sources
    # Higher similarity = lower contradiction
    contradiction_score = max(0.0, min(1.0, 1.0 - max_sim))

    # Assessment
    if contradiction_score < 0.25:
        assessment = "🟢 Response closely matches source documents. Low hallucination risk."
    elif contradiction_score < 0.50:
        assessment = "🟡 Response partially supported by sources. Some information may be inferred."
    elif contradiction_score < 0.75:
        assessment = "🟠 Response has limited support from sources. Review recommended."
    else:
        assessment = "🔴 Response significantly deviates from sources. High hallucination risk!"

    return {
        "contradiction_score": round(contradiction_score, 4),
        "similarity_scores": [round(s, 4) for s in similarities],
        "max_similarity": round(max_sim, 4),
        "avg_similarity": round(avg_sim, 4),
        "assessment": assessment,
    }


def check_cross_chunk_consistency(
    source_chunks: List[Dict[str, Any]],
    model
) -> Dict[str, Any]:
    """
    Check if retrieved source chunks are internally consistent with each other.
    Flags potential conflicting information across different sources.
    """
    if len(source_chunks) < 2:
        return {"consistent": True, "conflicts": [], "note": "Too few chunks to compare."}

    chunk_texts = [c.get("text", "") for c in source_chunks if c.get("text", "").strip()]
    if len(chunk_texts) < 2:
        return {"consistent": True, "conflicts": [], "note": "Too few valid chunks."}

    embeddings = model.encode(chunk_texts, convert_to_numpy=True).astype('float32')

    conflicts = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = compute_cosine_similarity(embeddings[i], embeddings[j])
            # If chunks are from the same scheme but very dissimilar, flag it
            meta_i = source_chunks[i].get("metadata", {})
            meta_j = source_chunks[j].get("metadata", {})
            same_scheme = meta_i.get("scheme", "") == meta_j.get("scheme", "")

            if same_scheme and sim < 0.3:
                conflicts.append({
                    "chunk_i": i,
                    "chunk_j": j,
                    "similarity": round(sim, 4),
                    "source_i": meta_i.get("source", "unknown"),
                    "source_j": meta_j.get("source", "unknown"),
                })

    return {
        "consistent": len(conflicts) == 0,
        "conflicts": conflicts,
        "note": f"Found {len(conflicts)} potential conflict(s)." if conflicts else "Sources are consistent.",
    }
