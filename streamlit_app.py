"""
Streamlit UI for the KL University RAG-Based Dataset Chatbot.
Provides chat interface, source citations with similarity scores,
custom dataset upload (CSV/JSON/TXT/PDF/DOCX), model selection,
dataset preview, and grounding evaluation.
"""

from pathlib import Path
import tempfile
import pandas as pd
import streamlit as st
from langchain_community.vectorstores import Chroma

from backend.config import DATA_DIR, OLLAMA_MODEL, SIMILARITY_THRESHOLD, TOP_K_RESULTS
from backend.document_loader import document_loader
from backend.rag_pipeline import rag_pipeline
from backend.vector_store import vector_store


class EphemeralVectorStore:
    """Lightweight in-memory Chroma wrapper for user-uploaded datasets."""

    def __init__(self, documents, embeddings):
        self.store = Chroma.from_documents(documents=documents, embedding=embeddings)
        self.total_chunks = len(documents)

    def get_relevant_context(self, query: str, k: int = TOP_K_RESULTS, min_score: float = SIMILARITY_THRESHOLD):
        results = self.store.similarity_search_with_score(query, k=k)
        if not results:
            return "", []
        context_parts = []
        sources = []
        for doc, score in results:
            similarity = vector_store._distance_to_similarity(score)
            if similarity < min_score:
                continue
            idx = len(sources) + 1
            source_name = doc.metadata.get("source", "uploaded_dataset")
            row_info = f" (row {doc.metadata['row']})" if "row" in doc.metadata else ""
            context_parts.append(f"[Source {idx}: {source_name}{row_info}]\n{doc.page_content}\n")
            sources.append(
                {
                    "content": doc.page_content,
                    "source": f"{source_name}{row_info}",
                    "relevance_score": similarity,
                }
            )
        if not context_parts:
            return "", []
        return "\n---\n".join(context_parts), sources


st.set_page_config(
    page_title="KLU RAG Dataset Chatbot",
    page_icon="🎓",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "custom_store" not in st.session_state:
    st.session_state.custom_store = None
if "custom_dataset_name" not in st.session_state:
    st.session_state.custom_dataset_name = None


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Configuration & Status")

        ollama_ok = rag_pipeline.check_ollama_health()
        db_ok = vector_store.is_initialized()
        chunk_count = (
            st.session_state.custom_store.total_chunks
            if st.session_state.custom_store is not None
            else vector_store.get_collection_count()
        )

        col1, col2 = st.columns(2)
        col1.metric("Vector DB", "Ready" if (db_ok or st.session_state.custom_store) else "Empty")
        col2.metric("Ollama", "Online" if ollama_ok else "Offline")
        st.caption(f"Indexed chunks: **{chunk_count}**")

        available_models = rag_pipeline.list_available_models()
        default_idx = available_models.index(OLLAMA_MODEL) if OLLAMA_MODEL in available_models else 0
        selected_model = st.selectbox("LLM Model (Ollama)", available_models, index=default_idx)

        top_k = st.slider("Top-K Retrieved Records", min_value=1, max_value=8, value=TOP_K_RESULTS)
        min_score = st.slider(
            "Min Similarity Threshold",
            min_value=0.0,
            max_value=0.9,
            value=float(SIMILARITY_THRESHOLD),
            step=0.05,
            help="Chunks below this similarity score are filtered out to prevent hallucinations.",
        )

        st.divider()
        st.subheader("📂 Upload Custom Dataset")
        uploaded_file = st.file_uploader(
            "Upload CSV, JSON, TXT, MD, PDF, or DOCX",
            type=["csv", "json", "txt", "md", "pdf", "docx"],
        )

        if uploaded_file is not None and st.button("Index Uploaded Dataset", use_container_width=True):
            with st.spinner("Cleaning & indexing dataset..."):
                suffix = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    docs = document_loader.load_single_file(tmp_path, source_label=uploaded_file.name)
                    chunks = document_loader.chunk_documents(docs)
                    if not chunks:
                        st.error("No valid records found in the uploaded file.")
                    else:
                        st.session_state.custom_store = EphemeralVectorStore(chunks, vector_store.embeddings)
                        st.session_state.custom_dataset_name = uploaded_file.name
                        st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}")
                finally:
                    tmp_path.unlink(missing_ok=True)

        if st.session_state.custom_store is not None:
            st.info(f"Active dataset: **{st.session_state.custom_dataset_name}**")
            if st.button("Reset to Default KLU Dataset", use_container_width=True):
                st.session_state.custom_store = None
                st.session_state.custom_dataset_name = None
                st.rerun()

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return selected_model, top_k, min_score


def ask_question(question: str, selected_model: str, top_k: int, min_score: float):
    active_store = st.session_state.custom_store or vector_store
    context, sources = active_store.get_relevant_context(question, k=top_k, min_score=min_score)
    if not context:
        return rag_pipeline.NOT_FOUND_MESSAGE, []
    prompt = rag_pipeline._build_prompt(question, context)
    answer = rag_pipeline._call_ollama(prompt, model_name=selected_model)
    return answer, sources


selected_model, top_k, min_score = render_sidebar()

st.title("🎓 KL University RAG Dataset Chatbot")
st.caption("Strictly grounded Retrieval-Augmented Generation using Sentence Transformers, ChromaDB, and Ollama")

tab_chat, tab_data, tab_eval = st.tabs(["💬 Chat", "📊 Dataset Explorer", "🧪 Grounding Evaluation"])

with tab_chat:
    suggested = [
        "What is the annual fee for B.Tech CSE?",
        "What are the eligibility criteria for B.Tech admission?",
        "What is the highest placement package in 2024?",
        "Who are the top recruiters at KL University?",
        "What is the capital of Mars?",
    ]
    st.markdown("**Quick Test Questions:**")
    btn_cols = st.columns(len(suggested))
    triggered_question = None
    for idx, q in enumerate(suggested):
        if btn_cols[idx].button(q, key=f"quick_{idx}", use_container_width=True):
            triggered_question = q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📄 Retrieved Sources ({len(msg['sources'])})"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(
                            f"**{i}. `{src['source']}`** — Similarity: `{src['relevance_score']:.2%}`"
                        )
                        st.code(src["content"], language="text")

    user_input = st.chat_input("Ask a question about the dataset...") or triggered_question
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner(f"Retrieving context & generating with {selected_model}..."):
                answer, sources = ask_question(user_input, selected_model, top_k, min_score)
            st.markdown(answer)
            if sources:
                with st.expander(f"📄 Retrieved Sources ({len(sources)})"):
                    for i, src in enumerate(sources, 1):
                        st.markdown(
                            f"**{i}. `{src['source']}`** — Similarity: `{src['relevance_score']:.2%}`"
                        )
                        st.code(src["content"], language="text")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

with tab_data:
    st.subheader("Structured FAQ Dataset (`data/klu_faq.csv`)")
    faq_path = DATA_DIR / "klu_faq.csv"
    if faq_path.exists():
        df = pd.read_csv(faq_path)
        cleaned = document_loader._clean_dataframe(df)
        st.write(f"Rows loaded: **{len(df)}** | After cleaning missing/duplicates: **{len(cleaned)}**")
        st.dataframe(cleaned, use_container_width=True)
    else:
        st.warning("data/klu_faq.csv not found.")

with tab_eval:
    st.subheader("Automated Grounding & Retrieval Evaluation")
    st.write("Run a quick check across factual, paraphrased, and out-of-dataset questions.")
    eval_cases = [
        ("What is the B.Tech CSE annual fee?", "2,90,000", True),
        ("How much does a Non-AC 4 sharing hostel room cost?", "89,500", True),
        ("Which entrance exams are accepted for MBA?", "KLMAT", True),
        ("Who won the 2022 FIFA World Cup?", rag_pipeline.NOT_FOUND_MESSAGE, False),
        ("What is the recipe for chocolate cake?", rag_pipeline.NOT_FOUND_MESSAGE, False),
    ]
    if st.button("Run Evaluation Suite"):
        rows = []
        for q, expected_kw, in_dataset in eval_cases:
            ans, srcs = ask_question(q, selected_model, top_k, min_score)
            top_sim = srcs[0]["relevance_score"] if srcs else 0.0
            passed = (expected_kw.lower() in ans.lower()) if in_dataset else (rag_pipeline.NOT_FOUND_MESSAGE.lower() in ans.lower())
            rows.append(
                {
                    "Question": q,
                    "Type": "In-Dataset" if in_dataset else "Out-of-Dataset",
                    "Top Similarity": f"{top_sim:.2%}",
                    "Answer": ans,
                    "Grounded Pass": "✅ Pass" if passed else "❌ Fail",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
