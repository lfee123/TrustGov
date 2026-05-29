"""
TrustGov AI - Region & Entity Filter
Extracts state, category, age, and scheme references from user queries.
"""
import re
from typing import Dict, List, Any, Optional
from utils import INDIAN_STATES, KNOWN_SCHEMES, SOCIAL_CATEGORIES


def extract_entities(query: str) -> Dict[str, Any]:
    """Extract region, category, age, and scheme entities from a user query."""
    query_lower = query.lower().strip()
    entities = {
        "states": [],
        "schemes": [],
        "categories": [],
        "age": None,
        "keywords": [],
    }

    # Extract states
    for state in INDIAN_STATES:
        if state in query_lower:
            entities["states"].append(state.title())

    # Extract scheme references
    for scheme_id, info in KNOWN_SCHEMES.items():
        for alias in info["aliases"]:
            if alias.lower() in query_lower:
                entities["schemes"].append(info["full_name"])
                break

    # Extract social categories
    for cat in SOCIAL_CATEGORIES:
        if cat in query_lower:
            entities["categories"].append(cat.upper())

    # Extract age
    age_match = re.search(r'(?:age|aged|years?\s*old)\s*[:\-]?\s*(\d{1,3})', query_lower)
    if not age_match:
        age_match = re.search(r'(\d{1,3})\s*(?:years?\s*old|yrs?\s*old)', query_lower)
    if age_match:
        age_val = int(age_match.group(1))
        if 0 < age_val < 150:
            entities["age"] = age_val

    # Extract keywords
    topic_keywords = [
        "eligibility", "documents", "benefits", "premium", "coverage",
        "application", "registration", "grievance", "helpline", "subsidy",
        "loan", "insurance", "pension", "housing", "income", "exclusion",
        "installment", "overdraft", "claim", "settlement"
    ]
    for kw in topic_keywords:
        if kw in query_lower:
            entities["keywords"].append(kw)

    return entities


def filter_chunks_by_metadata(chunks: List[Dict], entities: Dict[str, Any]) -> List[Dict]:
    """
    Filter retrieved chunks based on extracted entities.
    Boosts relevance of chunks matching the user's region/scheme context.
    """
    if not entities["states"] and not entities["schemes"]:
        return chunks

    scored_chunks = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        boost = 0.0

        # Boost for state match
        chunk_state = meta.get("state", "all_india").lower()
        if chunk_state == "all_india":
            boost += 0.05
        elif entities["states"]:
            for st in entities["states"]:
                if st.lower() in chunk_state:
                    boost += 0.15
                    break

        # Boost for scheme match
        chunk_scheme = meta.get("scheme", "").lower()
        if entities["schemes"]:
            for sch in entities["schemes"]:
                if sch.lower() in chunk_scheme or chunk_scheme in sch.lower():
                    boost += 0.15
                    break

        # Boost for keyword match
        chunk_text = chunk.get("text", "").lower()
        for kw in entities.get("keywords", []):
            if kw in chunk_text:
                boost += 0.03

        chunk_copy = dict(chunk)
        original_score = chunk_copy.get("score", 0.5)
        chunk_copy["score"] = min(original_score + boost, 1.0)
        chunk_copy["metadata_boost"] = boost
        scored_chunks.append(chunk_copy)

    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    return scored_chunks


def build_context_summary(entities: Dict[str, Any]) -> str:
    """Build a human-readable summary of extracted entities."""
    parts = []
    if entities["states"]:
        parts.append(f"📍 Region: {', '.join(entities['states'])}")
    if entities["schemes"]:
        parts.append(f"📋 Scheme: {', '.join(entities['schemes'])}")
    if entities["categories"]:
        parts.append(f"👥 Category: {', '.join(entities['categories'])}")
    if entities["age"]:
        parts.append(f"🎂 Age: {entities['age']} years")
    if entities["keywords"]:
        parts.append(f"🔑 Topics: {', '.join(entities['keywords'])}")
    return " | ".join(parts) if parts else "🔍 General query"
