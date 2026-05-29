"""
TrustGov AI - Policy Drift Detector
Compares old vs new versions of the same scheme to detect policy changes.
"""
import numpy as np
from typing import List, Dict, Any, Optional
from sample_data import SAMPLE_SCHEME_DATA, SAMPLE_SCHEME_DATA_V1


def detect_drift(
    scheme_key: str,
    model,
    current_data: Optional[Dict] = None,
    old_data: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Compare old and new versions of a scheme to identify policy changes.

    Args:
        scheme_key: Key identifying the scheme (e.g., "PM-KISAN")
        model: SentenceTransformer model for encoding
        current_data: Override for current version data
        old_data: Override for old version data

    Returns:
        Dict with drift analysis results.
    """
    # Get data
    if current_data is None:
        current_data = SAMPLE_SCHEME_DATA.get(scheme_key)
    if old_data is None:
        old_data = SAMPLE_SCHEME_DATA_V1.get(scheme_key)

    if not current_data or not old_data:
        return {
            "drift_detected": False,
            "error": f"Version comparison data not available for '{scheme_key}'.",
            "changes": [],
        }

    old_text = old_data["content"]
    new_text = current_data["content"]
    old_version = old_data.get("version", "1.0")
    new_version = current_data.get("version", "2.0")

    # Split into sections for granular comparison
    old_sections = _split_sections(old_text)
    new_sections = _split_sections(new_text)

    # Encode all sections
    old_texts = [s["text"] for s in old_sections]
    new_texts = [s["text"] for s in new_sections]

    if not old_texts or not new_texts:
        return {
            "drift_detected": False,
            "error": "Could not parse sections for comparison.",
            "changes": [],
        }

    old_embeddings = model.encode(old_texts, convert_to_numpy=True).astype("float32")
    new_embeddings = model.encode(new_texts, convert_to_numpy=True).astype("float32")

    changes = []

    # For each new section, find best match in old
    for i, new_sec in enumerate(new_sections):
        best_sim = 0.0
        best_old_idx = -1
        for j in range(len(old_embeddings)):
            dot = np.dot(new_embeddings[i], old_embeddings[j])
            norm = np.linalg.norm(new_embeddings[i]) * np.linalg.norm(old_embeddings[j])
            sim = float(dot / norm) if norm > 0 else 0.0
            if sim > best_sim:
                best_sim = sim
                best_old_idx = j

        if best_sim < 0.80:
            change_type = "MODIFIED" if best_sim > 0.5 else "NEW"
            changes.append({
                "section": new_sec.get("heading", f"Section {i+1}"),
                "type": change_type,
                "similarity": round(best_sim, 4),
                "new_content": new_sec["text"][:300],
                "old_content": old_texts[best_old_idx][:300] if best_old_idx >= 0 else "",
            })

    # Check for removed sections
    for j, old_sec in enumerate(old_sections):
        best_sim = 0.0
        for i in range(len(new_embeddings)):
            dot = np.dot(old_embeddings[j], new_embeddings[i])
            norm = np.linalg.norm(old_embeddings[j]) * np.linalg.norm(new_embeddings[i])
            sim = float(dot / norm) if norm > 0 else 0.0
            if sim > best_sim:
                best_sim = sim
        if best_sim < 0.5:
            changes.append({
                "section": old_sec.get("heading", f"Old Section {j+1}"),
                "type": "REMOVED",
                "similarity": round(best_sim, 4),
                "new_content": "",
                "old_content": old_sec["text"][:300],
            })

    drift_score = len(changes) / max(len(new_sections), 1)

    return {
        "drift_detected": len(changes) > 0,
        "scheme": current_data.get("title", scheme_key),
        "old_version": old_version,
        "new_version": new_version,
        "drift_score": round(min(drift_score, 1.0), 4),
        "num_changes": len(changes),
        "changes": changes,
        "summary": _generate_drift_summary(changes, old_version, new_version),
    }


def _split_sections(text: str) -> List[Dict[str, str]]:
    """Split text into numbered sections."""
    import re
    sections = []
    pattern = r'(\d+\.\s+[A-Z][A-Z\s/\(\)]*:)'
    parts = re.split(pattern, text)

    current_heading = "Introduction"
    current_text = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue
        if re.match(r'\d+\.\s+[A-Z]', part):
            if current_text.strip():
                sections.append({"heading": current_heading, "text": current_text.strip()})
            current_heading = part.rstrip(':').strip()
            current_text = ""
        else:
            current_text += " " + part

    if current_text.strip():
        sections.append({"heading": current_heading, "text": current_text.strip()})

    return sections if sections else [{"heading": "Full Document", "text": text}]


def _generate_drift_summary(changes: List[Dict], old_ver: str, new_ver: str) -> str:
    """Generate human-readable drift summary."""
    if not changes:
        return f"✅ No significant policy changes detected between v{old_ver} and v{new_ver}."

    new_count = sum(1 for c in changes if c["type"] == "NEW")
    mod_count = sum(1 for c in changes if c["type"] == "MODIFIED")
    rem_count = sum(1 for c in changes if c["type"] == "REMOVED")

    parts = [f"📋 Policy Drift Report (v{old_ver} → v{new_ver}):"]
    if new_count:
        parts.append(f"  🆕 {new_count} new section(s) added")
    if mod_count:
        parts.append(f"  ✏️ {mod_count} section(s) modified")
    if rem_count:
        parts.append(f"  🗑️ {rem_count} section(s) removed")

    return "\n".join(parts)


def get_available_schemes_for_drift() -> List[str]:
    """Return list of schemes that have version comparison data."""
    available = []
    for key in SAMPLE_SCHEME_DATA:
        if key in SAMPLE_SCHEME_DATA_V1:
            available.append(key)
    return available
