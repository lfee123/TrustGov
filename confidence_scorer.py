"""
TrustGov AI - Confidence Scorer
Computes composite confidence score: 0.6 * retrieval_score + 0.4 * (1 - contradiction_score)
"""
from typing import List, Dict, Any


def compute_confidence(
    retrieval_results: List[Dict[str, Any]],
    contradiction_result: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compute composite confidence score for a RAG response.

    Formula: confidence = 0.6 * retrieval_score + 0.4 * (1 - contradiction_score)

    Returns:
        Dict with confidence score, components, and interpretation.
    """
    # Retrieval score: average of top-k retrieval similarities
    if retrieval_results:
        scores = [r.get("score", 0.0) for r in retrieval_results]
        retrieval_score = sum(scores) / len(scores)
        top_retrieval_score = max(scores)
    else:
        retrieval_score = 0.0
        top_retrieval_score = 0.0

    # Contradiction score
    contradiction_score = contradiction_result.get("contradiction_score", 0.5)

    # Composite confidence
    confidence = 0.6 * retrieval_score + 0.4 * (1.0 - contradiction_score)
    confidence = max(0.0, min(1.0, confidence))

    # Interpretation
    if confidence >= 0.75:
        level = "HIGH"
        emoji = "✅"
        color = "#00C853"
        message = "Response is well-supported by source documents."
    elif confidence >= 0.50:
        level = "MEDIUM"
        emoji = "⚠️"
        color = "#FFD600"
        message = "Response is partially supported. Some information may need verification."
    else:
        level = "LOW"
        emoji = "🔴"
        color = "#FF1744"
        message = "Response has low support from sources. High risk of inaccuracy."

    return {
        "confidence_score": round(confidence, 4),
        "retrieval_score": round(retrieval_score, 4),
        "top_retrieval_score": round(top_retrieval_score, 4),
        "contradiction_score": round(contradiction_score, 4),
        "faithfulness_score": round(1.0 - contradiction_score, 4),
        "level": level,
        "emoji": emoji,
        "color": color,
        "message": message,
        "formula": f"0.6 × {retrieval_score:.3f} + 0.4 × {1.0 - contradiction_score:.3f} = {confidence:.3f}",
        "num_sources": len(retrieval_results),
    }


def format_confidence_display(confidence_data: Dict[str, Any]) -> str:
    """Format confidence data for display."""
    score = confidence_data["confidence_score"]
    pct = int(score * 100)
    bar_filled = "█" * (pct // 5)
    bar_empty = "░" * (20 - pct // 5)

    return (
        f"{confidence_data['emoji']} **Confidence: {pct}%** [{bar_filled}{bar_empty}]\n\n"
        f"📊 Retrieval Score: {confidence_data['retrieval_score']:.2f} | "
        f"🛡️ Faithfulness: {confidence_data['faithfulness_score']:.2f}\n\n"
        f"📐 Formula: `{confidence_data['formula']}`\n\n"
        f"💬 {confidence_data['message']}"
    )
