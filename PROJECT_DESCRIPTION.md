# KL University RAG Chatbot — Comprehensive Project Documentation & Review Guide

A complete, production-ready **Retrieval-Augmented Generation (RAG)** conversational AI system built for college inquiries, campus guidelines, academic curriculums, fee structures, admissions, and faculty details.

---

## 📑 Table of Contents
1. [Project Executive Summary](#1-project-executive-summary)
2. [Why RAG? (Problem Statement & Solution)](#2-why-rag-problem-statement--solution)
3. [System Architecture & Workflow](#3-system-architecture--workflow)
4. [Complete Technology Stack](#4-complete-technology-stack)
5. [Core Features Breakdown](#5-core-features-breakdown)
6. [Detailed Codebase Walkthrough](#6-detailed-codebase-walkthrough)
7. [Step-by-Step Execution Lifecycle](#7-step-by-step-execution-lifecycle)
8. [Configuration & Tuning Parameters](#8-configuration--tuning-parameters)
9. [Review & Viva Q&A Cheat Sheet](#9-review--viva-qa-cheat-sheet)

---

## 1. Project Executive Summary

The **KL University RAG Chatbot** is an intelligent, privacy-first conversational assistant that answers domain-specific questions about college admissions, academic courses, fee structures, hostel rules, placement records, and faculty contacts.

Unlike generic chatbots that guess or suffer from outdated information, this system utilizes **Retrieval-Augmented Generation (RAG)**:
- It grounds every answer in **actual college documentation** stored in a local vector database.
- It operates **completely offline / on-premises** using **Ollama (`phi3:mini` / `llama3`)** and local **HuggingFace embeddings** — eliminating external API subscription costs and protecting private institutional data.

---

## 2. Why RAG? (Problem Statement & Solution)

| Aspect | Standard LLM (ChatGPT / Plain LLaMA) | Fine-Tuning | Retrieval-Augmented Generation (This Project) |
| :--- | :--- | :--- | :--- |
| **Knowledge Source** | Static training data cutoff | Baked into model weights | **Dynamic, real-time external documents** |
| **Hallucination Risk** | High (makes up convincing facts) | Moderate to High | **Near Zero** (strictly restricted to provided context) |
| **Data Updates** | Requires retraining | Expensive re-training on GPUs | **Instant** (simply re-run indexing script on text/PDF files) |
| **Source Citations** | None / Fake references | None | **Transparent file & snippet citations** |
| **Cost & Compute** | Expensive API keys or huge cloud GPUs | High GPU training expense | **Runs on standard consumer PC CPU/GPU via Ollama** |

---

## 3. System Architecture & Workflow

```
[ COLLEGE DOCUMENTS ]
(Admissions, Fees, Courses, Faculty, Placements, Hostel)
         │
         ▼
[ Document Loader & Text Splitter ]  --> RecursiveCharacterTextSplitter (chunk: 1000, overlap: 200)
         │
         ▼
[ Embedding Model ]                  --> sentence-transformers/all-MiniLM-L6-v2 (384-d vectors)
         │
         ▼
[ Vector Database (ChromaDB) ]       --> Persistent vector storage on disk (vector_db/)
         │
═════════════════════════════════════════════════════════════════════════════════════════════
         │                           USER QUERY PIPELINE
         ▼
[ User Interface (React + Vite) ]    --> User asks: "What are the B.Tech CSE fees?"
         │
         ▼ (REST API /chat)
[ FastAPI Backend ]
         │
         ▼
[ Similarity Search in ChromaDB ]    --> Queries ChromaDB with cosine similarity (Top-K = 3)
         │
         ▼ (Retrieved Context Chunks)
[ Prompt Engine ]                    --> Injects retrieved document chunks into System Prompt
         │
         ▼
[ Local LLM (Ollama / phi3:mini) ]   --> Generates strictly grounded, factual answer
         │
         ▼
[ JSON Response with Sources ]       --> Sent back to React Frontend UI
```

---

## 4. Complete Technology Stack

### A. Frontend Layer
- **React 18 (`18.3.1`)**: Component-based reactive UI architecture.
- **Vite (`5.4.21`)**: Next-generation lightning-fast frontend tooling and build server.
- **Axios (`1.6.7`)**: Promise-based HTTP client with configured 2-minute timeouts to handle local LLM inference delays.
- **Modern Responsive CSS3**: Glassmorphism aesthetic, slide-out sidebar drawer, typing indicators, suggested quick-query chips, and clean mobile responsiveness.
- **Vite Proxy Engine**: Proxies all `/api` requests to `http://127.0.0.1:8000` to prevent Cross-Origin Resource Sharing (CORS) mismatch issues during development.

### B. Backend Layer
- **FastAPI (`0.119.0`)**: High-performance, asynchronous Python web framework based on Starlette and OpenAPI standards.
- **Uvicorn (`0.38.0`)**: ASGI web server implementation for Python.
- **Pydantic v2 (`2.12.3`)**: Strict data validation, schema enforcement, and auto-generated API specifications.
- **Python Dotenv (`1.1.1`)**: Dynamic environment configuration loader.

### C. Artificial Intelligence & Vector Processing
- **LangChain Core & Classic (`1.4.3`)**: Framework for developing context-aware LLM applications.
- **LangChain HuggingFace (`1.2.2`)**: Embeddings integration connecting LangChain to HuggingFace Sentence Transformers.
- **LangChain Community (`0.4.2`)**: Document loaders for PDF (`pypdf`), text (`TextLoader`), and Word documents (`python-docx`).
- **ChromaDB (`1.5.9`)**: Open-source, persistent vector database utilizing HNSW (Hierarchical Navigable Small World) graphs for nearest-neighbor similarity search.
- **Sentence-Transformers (`6.1.0`) / `all-MiniLM-L6-v2`**: Lightweight, ultra-fast embedding model that converts chunks of text into 384-dimensional dense semantic vector representations.
- **Ollama (`0.35.1`) with `phi3:mini` / `llama3`**: Local LLM inference engine running quantized models locally on consumer CPU/GPU.

---

## 5. Core Features Breakdown

1. **100% On-Premises & Private**:
   - Zero sensitive institutional data leaves your device.
   - Zero reliance on paid cloud API services like OpenAI, Anthropic, or Google Cloud.
2. **Context-Grounded Answers (Anti-Hallucination)**:
   - System prompt instructs the model to reply *"I don't have information about that in the college documents"* whenever relevant facts are absent from the context.
3. **Multi-Source Relevance Retrieval**:
   - Retrieves the top $K$ ($K=3$) most semantically relevant text chunks from across categories.
4. **Multi-Format Document Ingestion**:
   - Capable of processing `.txt`, `.pdf`, `.docx`, and `.md` files seamlessly.
5. **Real-Time System Health & Diagnostics**:
   - Dedicated `/health` endpoint checks both Vector Database initialization and Ollama service responsiveness.
   - Dedicated `/stats` endpoint reveals real-time chunk counts in the vector repository.
6. **Interactive Interactive UI with Quick Questions**:
   - Pre-populated chips for common student inquiries (admissions, highest package, hostel fees, HOD contacts).
   - Typing indicator and resilient error cards if the AI server encounters a timeout.

---

## 6. Detailed Codebase Walkthrough

```
KLU_RAG_CHATBOT-main/
│
├── backend/
│   ├── main.py              # FastAPI application, CORS, lifespan startup checks & endpoints
│   ├── config.py            # Central configuration, file paths, model selection, chunk sizes
│   ├── rag_pipeline.py      # Core RAG logic: vector retrieval, prompt building, Ollama invocation
│   ├── vector_store.py      # ChromaDB interface: embeddings initialization, indexing & search
│   ├── document_loader.py   # Document loading & RecursiveCharacterTextSplitter chunking
│   ├── schemas.py           # Pydantic models (ChatRequest, ChatResponse, HealthResponse, etc.)
│   ├── prompts/
│   │   └── system_prompt.txt # Prompt instructing the LLM on behavior & rules
│   └── .env                 # Backend environment variables
│
├── data/                    # College documentation repository (Categorized folders)
│   ├── academics/           # courses.txt
│   ├── admissions/          # admission_process.txt, eligibility.txt
│   ├── faculty/             # faculty_list.txt (Department heads & faculty)
│   ├── fees/                # btech_fees.txt, hostel_fees.txt
│   ├── hostel/              # hostel_rules.txt
│   └── placements/          # placement_2024.txt, recruiters.txt
│
├── frontend/                # React Vite web client
│   ├── src/
│   │   ├── App.jsx          # Main chat window, messages list, sidebar, suggested questions
│   │   ├── App.css          # Modern dark/light glassmorphism styling
│   │   ├── main.jsx         # React DOM root entry
│   │   └── services/
│   │       └── api.js       # Axios HTTP client with methods for /chat, /health, /stats
│   ├── package.json         # Frontend dependencies and run scripts
│   └── vite.config.js       # Vite dev server configuration with proxying
│
├── scripts/
│   └── index_data.py        # Offline batch script to load, chunk, embed, and store documents
│
├── vector_db/               # Persistent ChromaDB storage directory (created on index)
├── requirements.txt         # Python dependencies
└── .env                     # Root environment configuration
```

### Highlights of Key Files:

#### `backend/document_loader.py`
- Uses `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
- **Why chunk overlap?** If a sentence spans across two chunks, the 200-character overlap prevents loss of contextual meaning across boundaries.

#### `backend/vector_store.py`
- Initializes `HuggingFaceEmbeddings` using `sentence-transformers/all-MiniLM-L6-v2`.
- Handles indexing into ChromaDB and converts Euclidean distance into an interpretable similarity score (`1 - score`).

#### `backend/rag_pipeline.py`
- Connects to Ollama REST API at `http://localhost:11434/api/generate`.
- Constructs a structured prompt:
  ```text
  [System Rules]
  CONTEXT DOCUMENTS:
  [Source 1: data/fees/btech_fees.txt] ...
  USER QUESTION: What is the fee for B.Tech?
  ANSWER:
  ```

#### `backend/main.py`
- Implements FastAPI with a `lifespan` handler that logs Vector DB status upon launch.
- Exposes:
  - `GET /` — API metadata
  - `GET /health` — Diagnostic health check
  - `GET /stats` — Total chunks indexed
  - `POST /chat` — Main conversation pipeline

---

## 7. Step-by-Step Execution Lifecycle

### Phase 1: Ingestion & Indexing (Offline Preparation)
1. You run `python scripts/index_data.py`.
2. `document_loader.py` scans the `data/` subdirectories and extracts plain text from all documents.
3. The text splitter slices the raw text into chunks of 1,000 characters with 200 characters overlap.
4. Each chunk is passed through the `all-MiniLM-L6-v2` embedding model to generate a 384-dimensional vector.
5. Vectors, chunk text, and source file metadata are saved into the ChromaDB database inside `vector_db/`.

### Phase 2: User Query & Retrieval (Runtime)
1. The user enters a question into the React UI (`http://localhost:3000`).
2. React makes a POST request to `http://localhost:8000/chat`.
3. FastAPI forwards the question to `vector_store.get_relevant_context(question)`.
4. The user question is converted into an embedding vector using the same model.
5. ChromaDB performs a cosine similarity calculation against all indexed chunks and returns the Top-3 closest matches.

### Phase 3: Augmented Generation & Response
1. The retrieved text snippets are formatted and injected into the prompt along with the user's question.
2. The complete prompt is dispatched to the local Ollama instance (`phi3:mini`).
3. The model synthesizes a factual, natural response strictly bounded by the context.
4. FastAPI returns a structured JSON payload containing the answer and source documents to the React frontend.
5. React renders the assistant message and updates the conversation history.

---

## 8. Configuration & Tuning Parameters

All critical settings are easily configured via `.env`:

| Variable | Current Value | Description |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endpoint where Ollama service is listening |
| `OLLAMA_MODEL` | `phi3:mini` | The LLM used (can be changed to `llama3`, `mistral`, etc.) |
| `OLLAMA_TEMPERATURE` | `0.3` | Controls randomness (lower = more deterministic & factual) |
| `OLLAMA_MAX_TOKENS` | `512` | Upper limit on generated tokens for fast responses |
| `TOP_K_RESULTS` | `3` | Number of relevant chunks retrieved per query |
| `CHUNK_SIZE` | `1000` | Character count per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap character count between neighboring chunks |

---

## 9. Review & Viva Q&A Cheat Sheet

Prepare for questions your professors or evaluators are likely to ask:

### Q1: What is RAG, and why did you use it instead of fine-tuning?
> **Answer**: RAG stands for Retrieval-Augmented Generation. We chose RAG over fine-tuning because college data (such as fees, deadlines, and faculty lists) changes periodically. Fine-tuning an LLM is computationally expensive, requires powerful GPUs, and can still produce hallucinations. With RAG, updating our knowledge base is as simple as adding or editing text files and running an indexing script in seconds, with zero retraining cost and verifiable source citations.

### Q2: How does the vector database (ChromaDB) work?
> **Answer**: ChromaDB stores textual data as mathematical vectors in high-dimensional space (384 dimensions for `all-MiniLM-L6-v2`). When a user submits a query, that query is embedded into the same 384-dimensional space. ChromaDB uses approximate nearest neighbor algorithms (HNSW) to calculate the cosine distance between the query vector and document vectors, quickly returning the most semantically related chunks.

### Q3: What is the purpose of chunking, and why use chunk overlap?
> **Answer**: Large documents cannot be sent directly into the embedding model or LLM context window efficiently. Chunking divides long documents into digestible passages (1,000 characters). An overlap of 200 characters is maintained so that sentences cut off at chunk borders do not lose their semantic context or meaning during retrieval.

### Q4: How do you prevent hallucinations in your chatbot?
> **Answer**: We control hallucinations at three levels:
> 1. **Prompt Engineering**: The system prompt explicitly enforces: *"Answer ONLY using the provided context. If the answer is not in the context, say 'I don't have that information'."*
> 2. **Low Temperature**: Set `temperature=0.3`, which suppresses wild creative generation and forces focused, deterministic output.
> 3. **RAG Context Grounding**: The LLM only receives documents verified by the similarity search rather than relying on its generic pre-trained weights.

### Q5: Can this system work without an internet connection?
> **Answer**: Yes. Once the initial embedding model is downloaded and the Ollama model (`phi3:mini` or `llama3`) is pulled, the entire system runs 100% locally on localhost without requiring an internet connection.

### Q6: How does the frontend communicate with the backend?
> **Answer**: The frontend is built with React 18 and Vite. It utilizes Axios to send asynchronous REST calls to the FastAPI backend at `http://127.0.0.1:8000`. The Vite development configuration features a reverse proxy that maps requests starting with `/api` to the FastAPI backend, preventing CORS issues.
