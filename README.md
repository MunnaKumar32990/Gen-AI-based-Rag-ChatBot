# KLU RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Pandas**, **Sentence Transformers**, **ChromaDB**, **Ollama**, **FastAPI**, and **Streamlit**. It answers user questions strictly from the provided KL University dataset (or any user-uploaded CSV/JSON/TXT/PDF/DOCX file) and refuses out-of-dataset queries without hallucinating.

## Architecture

```text
User Question
   │
   ▼
Embedding Model (sentence-transformers/all-MiniLM-L6-v2)
   │
   ▼
Vector Database (ChromaDB, cosine similarity + threshold)
   │
   ▼
Top-k Relevant Records
   │
   ▼
Grounded LLM Prompt (Ollama: llama3.2:1b / phi3:mini / llama3)
   │
   ▼
Streamlit UI (Answer + Source Citations & Similarity Scores)
```

## Key Features

- **Strict Grounding & Anti-Hallucination**: Answers using only retrieved context; returns `"I could not find this information in the provided dataset."` when no relevant context is found.
- **Dataset Cleaning with Pandas**: Loads `.csv` and `.json` datasets, removes missing/empty rows and duplicate records, and converts rows into searchable chunks (`data/klu_faq.csv` + `data/*/*.txt`).
- **Streamlit UI (`streamlit_app.py`)**:
  - Chat interface with conversation history and quick test prompts.
  - Expandable source citations with similarity scores.
  - Model switcher (Ollama models), Top-K, and similarity threshold controls.
  - Upload-your-own-dataset support (`.csv`, `.json`, `.txt`, `.md`, `.pdf`, `.docx`).
  - Dataset Explorer and Grounding Evaluation tabs.
- **REST API (`backend/main.py`)**: Optional FastAPI server with `/chat`, `/health`, `/stats`, and Swagger docs (`/docs`).

## Project Structure

```text
KLU_RAG_CHATBOT-main/
├── backend/
│   ├── prompts/system_prompt.txt   # Strict RAG grounding instructions
│   ├── config.py                   # Paths, chunking, Ollama, and threshold config
│   ├── document_loader.py          # Pandas CSV/JSON cleaning & multi-format loaders
│   ├── vector_store.py             # ChromaDB indexing & similarity search
│   ├── rag_pipeline.py             # Retrieval + prompt formatting + Ollama client
│   ├── schemas.py                  # Pydantic request/response models
│   └── main.py                     # FastAPI REST API
├── data/
│   ├── klu_faq.csv                 # Structured KL University FAQ dataset
│   ├── academics/                  # Courses & grading
│   ├── admissions/                 # Admission process & eligibility
│   ├── faculty/                    # CSE faculty directory
│   ├── fees/                       # B.Tech & hostel fee structures
│   ├── hostel/                     # Hostel rules & facilities
│   └── placements/                 # 2024 placement stats & recruiters
├── scripts/
│   └── index_data.py               # Build/rebuild ChromaDB vector index
├── tests/
│   └── test_rag_e2e.py             # End-to-end tests & 12-question evaluation
├── vector_db/                      # Persistent ChromaDB storage
├── streamlit_app.py                # Streamlit web interface
├── requirements.txt                # Python dependencies
├── TEST_REPORT.md                  # Recorded 12-question grounding test results
└── .env                            # Environment configuration
```

## Setup & Run Instructions

### 1. Prerequisites
- Python 3.9+
- [Ollama](https://ollama.ai) installed and running (`ollama serve`)

Pull the default model:
```bash
ollama pull llama3.2:1b
```

### 2. Install Dependencies
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

### 3. Configure `.env` (Optional)
Default settings in `.env`:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:1b
OLLAMA_TEMPERATURE=0.2
OLLAMA_MAX_TOKENS=256
OLLAMA_KEEP_ALIVE=30m
TOP_K_RESULTS=3
LOG_LEVEL=INFO
```

### 4. Index the Dataset
```bash
python scripts/index_data.py
```

### 5. Launch the Streamlit App
```bash
python -m streamlit run streamlit_app.py
```
Open `http://localhost:8501` in your browser.

*(Optional)* Run the FastAPI backend independently:
```bash
python -m backend.main
```
Swagger API docs are available at `http://localhost:8000/docs`.

## Testing & Grounding Report

Run the automated end-to-end test suite (CSV/JSON cleaning, FastAPI endpoints, and 12 factual/paraphrased/out-of-dataset questions):
```bash
python tests/test_rag_e2e.py
```
See [TEST_REPORT.md](TEST_REPORT.md) for the recorded evaluation results (12/12 passed).
