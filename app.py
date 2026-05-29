"""
TrustGov AI - Main Streamlit Application
Trust-Adaptive Retrieval-Augmented Policy Intelligence System
"""
import streamlit as st
import os
import tempfile
import time

# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="TrustGov AI - Policy Intelligence",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        color: #b0b0d0;
        font-size: 1rem;
    }

    .confidence-card {
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        border-left: 5px solid;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }
    .confidence-high {
        background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
        border-left-color: #00C853;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #fff8e1, #fffde7);
        border-left-color: #FFD600;
    }
    .confidence-low {
        background: linear-gradient(135deg, #fce4ec, #ffebee);
        border-left-color: #FF1744;
    }

    .source-card {
        background: linear-gradient(135deg, #f5f5f5, #fafafa);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #e0e0e0;
        font-size: 0.88rem;
    }
    .source-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transform: translateY(-1px);
        transition: all 0.2s;
    }

    .entity-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.15rem;
        font-weight: 500;
    }

    .drift-card {
        background: linear-gradient(135deg, #e3f2fd, #e8eaf6);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1565c0;
    }

    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .stat-box h3 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .stat-box p {
        margin: 0.3rem 0 0 0;
        font-size: 0.85rem;
        opacity: 0.85;
    }

    .example-btn {
        background: #f0f0f0;
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.85rem;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    div[data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }

    .stChatMessage {
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Initialize Session State ────────────────────────────────────────────────
def init_session():
    defaults = {
        "index_data": None,
        "model": None,
        "chat_history": [],
        "index_built": False,
        "building_index": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ─── Load Models & Index ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_system():
    """Load embedding model and build/load FAISS index."""
    from retriever import load_embedding_model, build_index
    model = load_embedding_model()
    index_data = build_index(model=model)
    return model, index_data


def ensure_system_ready():
    """Ensure model and index are loaded."""
    if st.session_state.model is None or st.session_state.index_data is None:
        with st.spinner("🔧 Initializing TrustGov AI engine (first-time setup)..."):
            model, index_data = load_system()
            st.session_state.model = model
            st.session_state.index_data = index_data
            st.session_state.index_built = True


# ─── Response Generation ─────────────────────────────────────────────────────
def generate_response(query: str, context_chunks: list, entities: dict) -> str:
    """
    Generate a structured response from retrieved context chunks.
    This uses extractive summarization from the retrieved chunks.
    For LLM-based generation, configure API keys in sidebar.
    """
    if not context_chunks:
        return ("I couldn't find relevant information for your query in the loaded policy documents. "
                "Please try rephrasing your question or upload relevant scheme PDFs.")

    # Build structured response from top chunks
    response_parts = []
    response_parts.append(f"Based on the available policy documents, here is what I found:\n")

    seen_content = set()
    for i, chunk in enumerate(context_chunks[:4]):
        text = chunk.get("text", "").strip()
        meta = chunk.get("metadata", {})
        source = meta.get("scheme", meta.get("source", "Unknown"))

        # Avoid duplicating very similar content
        text_key = text[:100]
        if text_key in seen_content:
            continue
        seen_content.add(text_key)

        response_parts.append(f"**From {source}:**\n{text}\n")

    # Add entity context
    if entities.get("schemes"):
        response_parts.append(f"\n*This information pertains to: {', '.join(entities['schemes'])}*")

    if entities.get("states"):
        response_parts.append(f"\n*Region context: {', '.join(entities['states'])}*")

    return "\n".join(response_parts)


# ─── Process Query Pipeline ──────────────────────────────────────────────────
def process_query(query: str) -> dict:
    """Full RAG pipeline: extract entities → retrieve → generate → score."""
    from region_filter import extract_entities, filter_chunks_by_metadata, build_context_summary
    from retriever import search
    from contradiction_checker import check_contradiction
    from confidence_scorer import compute_confidence

    model = st.session_state.model
    index_data = st.session_state.index_data

    # Step 1: Entity extraction
    entities = extract_entities(query)
    context_summary = build_context_summary(entities)

    # Step 2: FAISS retrieval
    raw_results = search(query, index_data, top_k=8)

    # Step 3: Metadata-aware filtering/boosting
    filtered_results = filter_chunks_by_metadata(raw_results, entities)
    top_results = filtered_results[:5]

    # Step 4: Generate response
    response = generate_response(query, top_results, entities)

    # Step 5: Contradiction check
    contradiction = check_contradiction(response, top_results, model)

    # Step 6: Confidence scoring
    confidence = compute_confidence(top_results, contradiction)

    return {
        "query": query,
        "response": response,
        "entities": entities,
        "context_summary": context_summary,
        "sources": top_results,
        "contradiction": contradiction,
        "confidence": confidence,
    }


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🏛️ TrustGov AI")
        st.markdown("*Hallucination-Aware Policy Intelligence*")
        st.divider()

        # System Status
        st.markdown("### 📊 System Status")
        if st.session_state.index_built and st.session_state.index_data:
            num_chunks = len(st.session_state.index_data.get("chunks", []))
            st.success(f"✅ Index loaded — {num_chunks} chunks")
        else:
            st.warning("⏳ Index not yet built")

        st.divider()

        # PDF Upload
        st.markdown("### 📄 Upload Policy PDFs")
        uploaded_files = st.file_uploader(
            "Add scheme documents",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
        )
        if uploaded_files:
            from retriever import add_pdf_to_index
            from utils import DATA_DIR, ensure_directories
            ensure_directories()

            for uploaded_file in uploaded_files:
                save_path = os.path.join(DATA_DIR, uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    st.session_state.index_data = add_pdf_to_index(
                        save_path, st.session_state.index_data
                    )
                st.success(f"✅ Added: {uploaded_file.name}")

        st.divider()

        # Rebuild Index
        st.markdown("### 🔄 Index Management")
        if st.button("🔄 Rebuild Index", use_container_width=True):
            from retriever import build_index
            with st.spinner("Rebuilding FAISS index..."):
                st.session_state.index_data = build_index(
                    model=st.session_state.model, force_rebuild=True
                )
            st.success("✅ Index rebuilt!")
            st.rerun()

        st.divider()

        # Drift Detection
        st.markdown("### 🔍 Policy Drift Detection")
        from drift_detector import get_available_schemes_for_drift
        drift_schemes = get_available_schemes_for_drift()

        if drift_schemes:
            selected_scheme = st.selectbox("Select scheme to compare:", drift_schemes)
            if st.button("🔎 Detect Drift", use_container_width=True):
                st.session_state["run_drift"] = selected_scheme
        else:
            st.info("No version comparison data available.")

        st.divider()

        # Info
        st.markdown("### 📚 Loaded Schemes")
        from sample_data import SAMPLE_SCHEME_DATA
        for key, data in SAMPLE_SCHEME_DATA.items():
            st.markdown(f"• **{key}** (v{data['version']})")

        st.divider()
        st.caption("Built with ❤️ using FAISS + Sentence Transformers")
        st.caption("© 2026 TrustGov AI")


# ─── Main Content ────────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="main-header">
        <h1>🏛️ TrustGov AI</h1>
        <p>Trust-Adaptive Retrieval-Augmented Policy Intelligence System — Hallucination-Aware, Region-Aware Government Scheme Assistant for India</p>
    </div>
    """, unsafe_allow_html=True)


def render_stats():
    """Render quick stats row."""
    if st.session_state.index_data:
        num_chunks = len(st.session_state.index_data.get("chunks", []))
        from sample_data import SAMPLE_SCHEME_DATA
        num_schemes = len(SAMPLE_SCHEME_DATA)
        num_pdfs = len([f for f in os.listdir(os.path.join(os.path.dirname(__file__), "data"))
                       if f.endswith('.pdf')]) if os.path.exists(
                           os.path.join(os.path.dirname(__file__), "data")) else 0
    else:
        num_chunks = 0
        num_schemes = 0
        num_pdfs = 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="stat-box"><h3>{num_schemes}</h3><p>Built-in Schemes</p></div>""",
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="stat-box"><h3>{num_chunks}</h3><p>Knowledge Chunks</p></div>""",
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="stat-box"><h3>{num_pdfs}</h3><p>Uploaded PDFs</p></div>""",
                    unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="stat-box"><h3>5</h3><p>Trust Metrics</p></div>""",
                    unsafe_allow_html=True)


def render_example_queries():
    """Render clickable example queries."""
    from utils import EXAMPLE_QUERIES
    st.markdown("#### 💡 Try an example query:")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUERIES[:6]):
        with cols[i % 2]:
            if st.button(q, key=f"example_{i}", use_container_width=True):
                st.session_state["pending_query"] = q
                st.rerun()


def render_confidence_panel(confidence: dict):
    """Render the confidence meter panel."""
    score = confidence["confidence_score"]
    pct = int(score * 100)

    if confidence["level"] == "HIGH":
        css_class = "confidence-high"
    elif confidence["level"] == "MEDIUM":
        css_class = "confidence-medium"
    else:
        css_class = "confidence-low"

    st.markdown(f"""
    <div class="confidence-card {css_class}">
        <h4>{confidence['emoji']} Confidence Score: {pct}%</h4>
        <div style="background: #e0e0e0; border-radius:10px; height:14px; margin:8px 0;">
            <div style="background:{confidence['color']}; width:{pct}%; height:14px;
                        border-radius:10px; transition: width 0.5s;"></div>
        </div>
        <p style="margin:8px 0 4px 0;"><strong>📐 Formula:</strong> <code>{confidence['formula']}</code></p>
        <p style="margin:4px 0;"><strong>📊 Retrieval:</strong> {confidence['retrieval_score']:.2f} |
           <strong>🛡️ Faithfulness:</strong> {confidence['faithfulness_score']:.2f} |
           <strong>📚 Sources:</strong> {confidence['num_sources']}</p>
        <p style="margin:4px 0;">💬 {confidence['message']}</p>
    </div>
    """, unsafe_allow_html=True)


def render_sources_panel(sources: list):
    """Render source citations panel."""
    if not sources:
        st.info("No sources found.")
        return

    for i, src in enumerate(sources):
        meta = src.get("metadata", {})
        score = src.get("score", 0)
        text_preview = src.get("text", "")[:250] + "..."

        source_name = meta.get("source", "Unknown")
        scheme = meta.get("scheme", "N/A")
        version = meta.get("version", "N/A")
        chunk_id = meta.get("chunk_id", "?")
        total = meta.get("total_chunks", "?")
        score_pct = int(score * 100)

        st.markdown(f"""
        <div class="source-card">
            <strong>📄 {source_name}</strong> — Chunk {chunk_id}/{total} — Match: <strong>{score_pct}%</strong>
            <br><small>📋 Scheme: {scheme} | 📌 Version: v{version}</small>
            <br><small style="color:#666;">{text_preview}</small>
        </div>
        """, unsafe_allow_html=True)


def render_entities_panel(entities: dict, context_summary: str):
    """Render extracted entities."""
    st.markdown(f"**{context_summary}**")

    badges_html = ""
    for scheme in entities.get("schemes", []):
        badges_html += f'<span class="entity-badge">📋 {scheme}</span> '
    for state in entities.get("states", []):
        badges_html += f'<span class="entity-badge">📍 {state}</span> '
    for cat in entities.get("categories", []):
        badges_html += f'<span class="entity-badge">👥 {cat}</span> '
    if entities.get("age"):
        badges_html += f'<span class="entity-badge">🎂 {entities["age"]} yrs</span> '
    for kw in entities.get("keywords", []):
        badges_html += f'<span class="entity-badge">🔑 {kw}</span> '

    if badges_html:
        st.markdown(badges_html, unsafe_allow_html=True)


def render_drift_results(scheme_key: str):
    """Render policy drift detection results."""
    from drift_detector import detect_drift

    with st.spinner(f"Analyzing policy drift for {scheme_key}..."):
        result = detect_drift(scheme_key, st.session_state.model)

    if result.get("error"):
        st.error(result["error"])
        return

    st.markdown(f"""
    <div class="drift-card">
        <h4>📋 {result['scheme']}</h4>
        <p><strong>Version:</strong> v{result['old_version']} → v{result['new_version']} |
           <strong>Drift Score:</strong> {int(result['drift_score']*100)}% |
           <strong>Changes:</strong> {result['num_changes']}</p>
        <p>{result['summary']}</p>
    </div>
    """, unsafe_allow_html=True)

    if result["changes"]:
        for change in result["changes"]:
            icon = {"NEW": "🆕", "MODIFIED": "✏️", "REMOVED": "🗑️"}.get(change["type"], "📝")
            with st.expander(f"{icon} {change['type']}: {change['section']} (similarity: {change['similarity']})"):
                if change.get("old_content"):
                    st.markdown("**Old Version:**")
                    st.text(change["old_content"])
                if change.get("new_content"):
                    st.markdown("**New Version:**")
                    st.text(change["new_content"])


def render_contradiction_panel(contradiction: dict):
    """Render hallucination risk panel."""
    score = contradiction["contradiction_score"]
    from utils import get_risk_level
    risk = get_risk_level(score)

    st.markdown(f"**Hallucination Risk:** {risk}")
    st.markdown(f"**Max Source Similarity:** {contradiction['max_similarity']:.2f} | "
                f"**Avg Similarity:** {contradiction['avg_similarity']:.2f}")
    st.markdown(f"{contradiction['assessment']}")


# ─── Main App ────────────────────────────────────────────────────────────────
def main():
    render_sidebar()
    render_header()

    # Initialize system
    ensure_system_ready()

    render_stats()
    st.markdown("---")

    # Tab layout
    tab_chat, tab_drift, tab_about = st.tabs(["💬 Policy Chat", "🔍 Drift Detection", "ℹ️ About"])

    # ── Chat Tab ──────────────────────────────────────────────────────────
    with tab_chat:
        # Show examples if no chat history
        if not st.session_state.chat_history:
            render_example_queries()
            st.markdown("---")

        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

                if msg["role"] == "assistant" and "result_data" in msg:
                    rd = msg["result_data"]
                    with st.expander("📊 Confidence & Trust Metrics", expanded=False):
                        render_confidence_panel(rd["confidence"])

                    with st.expander("🔍 Extracted Entities", expanded=False):
                        render_entities_panel(rd["entities"], rd["context_summary"])

                    with st.expander("⚠️ Hallucination Check", expanded=False):
                        render_contradiction_panel(rd["contradiction"])

                    with st.expander(f"📚 Source Citations ({len(rd['sources'])} sources)", expanded=False):
                        render_sources_panel(rd["sources"])

        # Handle pending query from example buttons
        pending = st.session_state.pop("pending_query", None)

        # Chat input
        user_input = st.chat_input("Ask about any Indian government scheme...")
        query = pending or user_input

        if query:
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            # Process
            with st.chat_message("assistant"):
                with st.spinner("🔎 Retrieving and analyzing policy documents..."):
                    result = process_query(query)

                st.markdown(result["response"])

                # Show metrics inline
                with st.expander("📊 Confidence & Trust Metrics", expanded=True):
                    render_confidence_panel(result["confidence"])

                with st.expander("🔍 Extracted Entities", expanded=False):
                    render_entities_panel(result["entities"], result["context_summary"])

                with st.expander("⚠️ Hallucination Check", expanded=False):
                    render_contradiction_panel(result["contradiction"])

                with st.expander(f"📚 Source Citations ({len(result['sources'])} sources)", expanded=False):
                    render_sources_panel(result["sources"])

            # Save to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["response"],
                "result_data": result,
            })

    # ── Drift Detection Tab ───────────────────────────────────────────────
    with tab_drift:
        st.markdown("### 🔍 Policy Drift Detection")
        st.markdown("Compare old and new versions of government schemes to identify policy changes.")

        from drift_detector import get_available_schemes_for_drift
        available = get_available_schemes_for_drift()

        if available:
            col1, col2 = st.columns([3, 1])
            with col1:
                scheme = st.selectbox("Select a scheme:", available, key="drift_tab_scheme")
            with col2:
                st.markdown("<br>", unsafe_allow_html=True)
                run_drift = st.button("🔎 Analyze Drift", use_container_width=True)

            if run_drift or st.session_state.get("run_drift"):
                s = st.session_state.pop("run_drift", None) or scheme
                render_drift_results(s)
        else:
            st.info("No schemes with version comparison data available.")

    # ── About Tab ─────────────────────────────────────────────────────────
    with tab_about:
        st.markdown("""
        ### 🏛️ About TrustGov AI

        **TrustGov AI** is a Trust-Adaptive Retrieval-Augmented Policy Intelligence System
        designed for Indian government schemes. It provides:

        - **🔍 Smart Retrieval**: FAISS-powered semantic search over policy documents
        - **🎯 Entity Extraction**: Automatic detection of states, schemes, categories, and age from queries
        - **📊 Confidence Scoring**: Composite score using `0.6 × retrieval + 0.4 × faithfulness`
        - **⚠️ Hallucination Detection**: Cosine similarity-based contradiction checking
        - **🔄 Policy Drift Detection**: Compare old vs new scheme versions
        - **📄 PDF Support**: Upload and index custom policy documents
        - **📚 Source Citations**: Full traceability with file names and chunk references

        ### 🛠️ Tech Stack
        - **Streamlit** — UI & backend
        - **FAISS** — Vector similarity search
        - **Sentence Transformers** — `all-MiniLM-L6-v2` embeddings
        - **PyPDF2** — PDF parsing
        - **NumPy / scikit-learn** — Similarity computations

        ### 📋 Built-in Schemes
        1. **PM-KISAN** — Farmer income support
        2. **PMFBY** — Crop insurance
        3. **PMAY** — Housing for all
        4. **PMJDY** — Financial inclusion
        5. **Ayushman Bharat** — Health assurance

        ### 📐 Confidence Formula
        ```
        confidence = 0.6 × retrieval_score + 0.4 × (1 - contradiction_score)
        ```

        ### 🎨 Color Coding
        - 🟢 **Green** (≥75%) — High confidence, well-supported
        - 🟡 **Yellow** (50-75%) — Medium confidence, partially supported
        - 🔴 **Red** (<50%) — Low confidence, high hallucination risk
        """)


if __name__ == "__main__":
    main()
