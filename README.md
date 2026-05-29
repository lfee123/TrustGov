# TrustGov AI

TrustGov AI is a hallucination-aware, retrieval-augmented policy intelligence assistant focused on Indian government schemes. It combines semantic search, region-aware metadata extraction, confidence scoring, contradiction detection, and policy drift analysis to deliver traceable, trustworthy answers from policy documents.

## Key Features

- Semantic retrieval using FAISS and sentence-transformer embeddings
- Region-aware entity extraction (states, schemes, categories, age, keywords)
- Confidence scoring with retrieval and faithfulness components
- Hallucination/contradiction detection with source similarity checks
- Source citations for every response
- Policy drift detection for version comparisons
- PDF ingestion and incremental vector index updates
- Streamlit-based interactive UI with chat and analysis tabs

## Quick Start

1. Navigate to the project folder:

   ```powershell
   cd c:\Users\deshw\OneDrive\Desktop\PROJECTS\TrustGov
   ```

2. (Recommended) Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Run the app:

   ```powershell
   streamlit run app.py
   ```

5. Open the browser at `http://localhost:8501`.

## Project Structure

- `app.py` - Main Streamlit application
- `retriever.py` - FAISS search and index building
- `region_filter.py` - Query entity extraction and metadata filtering
- `confidence_scorer.py` - Composite confidence scoring
- `contradiction_checker.py` - Hallucination and contradiction detection
- `drift_detector.py` - Policy drift comparison
- `utils.py` - Helpers, constants, and config
- `sample_data.py` - Built-in scheme dataset
- `requirements.txt` - Python dependencies
- `data/` - PDF upload storage
- `vectorstore/` - Saved FAISS index files
- `info.txt` - Project documentation
- `instructions.txt` - Setup and usage instructions

## Usage Notes

- The first run builds the vector index and may take a few minutes.
- Use the sidebar to upload new policy PDFs or rebuild the index.
- The app displays confidence scores and source citations for each answer.
- Drift detection compares older and newer versions of policy documents.

## Supported Schemes

Built-in data includes major Indian government schemes such as:
- PM-KISAN
- PMFBY
- PMAY
- PMJDY
- Ayushman Bharat

## License

MIT License

## Additional Documentation

For more detail, refer to `info.txt` and `instructions.txt` in the project root.
