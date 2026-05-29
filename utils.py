"""
TrustGov AI - Utility Functions
"""
import os, re, hashlib
from datetime import datetime
from typing import List, Optional

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
VECTORSTORE_DIR = os.path.join(PROJECT_ROOT, "vectorstore")
FAISS_INDEX_PATH = os.path.join(VECTORSTORE_DIR, "index.faiss")
METADATA_PATH = os.path.join(VECTORSTORE_DIR, "metadata.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
HIGH_CONFIDENCE = 0.75
MEDIUM_CONFIDENCE = 0.50

INDIAN_STATES = [
    "andhra pradesh","arunachal pradesh","assam","bihar","chhattisgarh",
    "goa","gujarat","haryana","himachal pradesh","jharkhand","karnataka",
    "kerala","madhya pradesh","maharashtra","manipur","meghalaya",
    "mizoram","nagaland","odisha","punjab","rajasthan","sikkim",
    "tamil nadu","telangana","tripura","uttar pradesh","uttarakhand",
    "west bengal","delhi","jammu and kashmir","ladakh","chandigarh",
    "puducherry","andaman and nicobar"
]

KNOWN_SCHEMES = {
    "pm-kisan": {"full_name":"Pradhan Mantri Kisan Samman Nidhi","aliases":["pm kisan","kisan samman","kisan nidhi","pmkisan","pm-kisan"],"category":"agriculture","target":"farmers"},
    "pmfby": {"full_name":"Pradhan Mantri Fasal Bima Yojana","aliases":["fasal bima","crop insurance","pmfby","pm fasal bima"],"category":"agriculture","target":"farmers"},
    "pmay": {"full_name":"Pradhan Mantri Awas Yojana","aliases":["awas yojana","housing scheme","pmay","pm awas"],"category":"housing","target":"economically weaker sections"},
    "pmjdy": {"full_name":"Pradhan Mantri Jan Dhan Yojana","aliases":["jan dhan","bank account scheme","pmjdy","pm jan dhan"],"category":"financial inclusion","target":"unbanked population"},
    "ayushman-bharat": {"full_name":"Ayushman Bharat PM Jan Arogya Yojana","aliases":["ayushman bharat","pmjay","jan arogya","health insurance scheme","ab-pmjay"],"category":"healthcare","target":"poor and vulnerable families"},
    "mudra": {"full_name":"Pradhan Mantri MUDRA Yojana","aliases":["mudra loan","mudra yojana","pmmy"],"category":"entrepreneurship","target":"micro enterprises"},
    "ujjwala": {"full_name":"Pradhan Mantri Ujjwala Yojana","aliases":["ujjwala","lpg scheme","free gas connection","pmuy"],"category":"energy","target":"BPL households"},
    "skill-india": {"full_name":"Skill India Mission","aliases":["skill india","pmkvy","kaushal vikas","skill development"],"category":"skill development","target":"youth"},
}

SOCIAL_CATEGORIES = ["general","obc","sc","st","ews","bpl","apl","minority","women","senior citizen","differently abled","farmer","student","widow"]

EXAMPLE_QUERIES = [
    "What is the eligibility criteria for PM-KISAN?",
    "How much insurance coverage does Ayushman Bharat provide?",
    "What are the premium rates for Fasal Bima Yojana?",
    "Who can apply for Pradhan Mantri Awas Yojana?",
    "What documents are needed for Jan Dhan account?",
    "Tell me about PMAY eligibility for EWS category",
    "What is the overdraft facility in PMJDY?",
    "Has PM-KISAN eligibility changed from the earlier version?",
    "Compare old and new version of PM-KISAN scheme",
    "What are the exclusion criteria in PM-KISAN?",
]

def ensure_directories():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

def get_pdf_files() -> List[str]:
    ensure_directories()
    return [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.lower().endswith('.pdf')]

def compute_file_hash(filepath: str) -> str:
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_version_from_text(text: str) -> Optional[str]:
    for pat in [r'[Vv]ersion\s*[:\-]?\s*(\d+\.?\d*)', r'v(\d+\.?\d*)']:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return None

def extract_scheme_name_from_text(text: str) -> Optional[str]:
    for sid, info in KNOWN_SCHEMES.items():
        for alias in info["aliases"]:
            if alias.lower() in text.lower():
                return info["full_name"]
    return None

def format_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def truncate_text(text: str, max_length: int = 300) -> str:
    return text if len(text) <= max_length else text[:max_length].rsplit(' ', 1)[0] + "..."

def get_confidence_color(score: float) -> str:
    if score >= HIGH_CONFIDENCE: return "#00C853"
    elif score >= MEDIUM_CONFIDENCE: return "#FFD600"
    else: return "#FF1744"

def get_confidence_label(score: float) -> str:
    if score >= HIGH_CONFIDENCE: return "✅ High Confidence"
    elif score >= MEDIUM_CONFIDENCE: return "⚠️ Medium Confidence"
    else: return "🔴 Low Confidence"

def get_risk_level(contradiction_score: float) -> str:
    if contradiction_score < 0.25: return "🟢 Low Risk"
    elif contradiction_score < 0.50: return "🟡 Moderate Risk"
    else: return "🔴 High Risk"
