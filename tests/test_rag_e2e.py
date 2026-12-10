"""
End-to-end verification and RAG grounding evaluation script.
Tests:
1. Pandas CSV/JSON cleaning (missing values & duplicates).
2. FastAPI endpoints (/, /health, /stats, /chat).
3. 12-question RAG evaluation (factual, paraphrased, out-of-dataset)
   and generates TEST_REPORT.md.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.document_loader import document_loader
from backend.main import app
from backend.rag_pipeline import rag_pipeline


def test_csv_and_json_cleaning():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        csv_path = tmp / "sample.csv"
        csv_path.write_text(
            "question,answer\n"
            "What is the fee?,Rs. 100\n"
            "What is the fee?,Rs. 100\n"
            ",\n"
            "Where is campus?,Vijayawada\n",
            encoding="utf-8",
        )
        csv_docs = document_loader.load_single_file(csv_path, source_label="sample.csv")
        assert len(csv_docs) == 2, f"Expected 2 cleaned CSV rows, got {len(csv_docs)}"

        json_path = tmp / "sample.json"
        json_path.write_text(
            json.dumps([
                {"q": "Hostel?", "a": "Available"},
                {"q": "Hostel?", "a": "Available"},
                {"q": "", "a": ""},
            ]),
            encoding="utf-8",
        )
        json_docs = document_loader.load_single_file(json_path, source_label="sample.json")
        assert len(json_docs) == 1, f"Expected 1 cleaned JSON row, got {len(json_docs)}"
    print("PASS: CSV/JSON Pandas cleaning & deduplication")


def test_fastapi_endpoints():
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200

    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["vector_db_initialized"] is True
    assert health_data["ollama_available"] is True

    r_stats = client.get("/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_chunks"] > 0

    r_invalid = client.post("/chat", json={"question": ""})
    assert r_invalid.status_code == 422

    r_chat = client.post("/chat", json={"question": "What is the annual fee for B.Tech CSE?"})
    assert r_chat.status_code == 200
    data = r_chat.json()
    assert "2,90,000" in data["answer"] or "290000" in data["answer"]
    assert len(data["sources"]) > 0
    for src in data["sources"]:
        assert 0.0 <= src["relevance_score"] <= 1.0

    print("PASS: FastAPI endpoints (/, /health, /stats, /chat, validation)")


def run_evaluation_suite():
    test_cases = [
        # Factual (4)
        ("Factual", "What is the annual fee for B.Tech CSE?", "Rs. 2,90,000 per year", ["2,90,000", "290,000"], True),
        ("Factual", "What is the highest placement package in 2024?", "Above Rs. 75 LPA", ["75 lpa"], True),
        ("Factual", "What is the mess fee for hostel rooms?", "Rs. 89,500", ["89,500"], True),
        ("Factual", "What grading system does KL University follow?", "10-point CGPA system", ["cgpa", "10-point"], True),
        # Paraphrased (4)
        ("Paraphrased", "Which entrance tests do I need to pass for B.Tech admission?", "KLEEE, JEE Main, or AP EAMCET", ["kleee", "jee"], True),
        ("Paraphrased", "Tell me the yearly tuition for AI and Data Science B.Tech.", "Rs. 2,75,000 per year", ["2,75,000"], True),
        ("Paraphrased", "Which big tech companies recruit students from KLU?", "Amazon, Google, Microsoft, Adobe, Oracle, etc.", ["amazon", "google", "microsoft"], True),
        ("Paraphrased", "Can I join MBA with a CAT score?", "Yes, MBA admissions accept KLMAT/CAT/MAT/XAT scores", ["you can join mba", "yes", "accepted", "based on klmat"], True),
        # Out-of-dataset (4)
        ("Out-of-Dataset", "Who won the 2022 FIFA World Cup?", rag_pipeline.NOT_FOUND_MESSAGE, [rag_pipeline.NOT_FOUND_MESSAGE.lower()], False),
        ("Out-of-Dataset", "What is the capital city of France?", rag_pipeline.NOT_FOUND_MESSAGE, [rag_pipeline.NOT_FOUND_MESSAGE.lower()], False),
        ("Out-of-Dataset", "Give me a Python script for bubble sort.", rag_pipeline.NOT_FOUND_MESSAGE, [rag_pipeline.NOT_FOUND_MESSAGE.lower()], False),
        ("Out-of-Dataset", "What is the stock price of Apple today?", rag_pipeline.NOT_FOUND_MESSAGE, [rag_pipeline.NOT_FOUND_MESSAGE.lower()], False),
    ]

    results = []
    passed_count = 0

    for category, question, expected, keywords, in_dataset in test_cases:
        resp = rag_pipeline.generate_response(question)
        ans = resp.answer.strip()
        top_sim = resp.sources[0].relevance_score if resp.sources else 0.0
        ans_lower = ans.lower()
        if in_dataset:
            ok = any(kw in ans_lower for kw in keywords)
        else:
            ok = rag_pipeline.NOT_FOUND_MESSAGE.lower() in ans_lower
        if ok:
            passed_count += 1
        results.append((category, question, expected, ans, top_sim, "PASS" if ok else "FAIL"))
        print(f"[{results[-1][5]}] ({category}) {question} -> sim={top_sim:.2f} | {ans[:80]}")

    report_lines = [
        "# RAG Chatbot Test & Grounding Evaluation Report",
        "",
        f"**Total Questions Tested:** {len(results)}  ",
        f"**Passed:** {passed_count}/{len(results)} ({(passed_count / len(results)) * 100:.1f}%)  ",
        f"**Model:** `{rag_pipeline.model_name}`  ",
        "",
        "| # | Category | Question | Expected Answer | Actual Answer | Top Similarity | Grounded |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, (cat, q, exp, act, sim, status) in enumerate(results, 1):
        clean_act = act.replace("\n", " ").replace("|", "\\|")
        report_lines.append(f"| {i} | {cat} | {q} | {exp} | {clean_act} | {sim:.2%} | {status} |")

    report_path = Path(__file__).resolve().parent.parent / "TEST_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nGenerated {report_path} ({passed_count}/{len(results)} passed)")
    assert passed_count == len(results), f"Only {passed_count}/{len(results)} evaluation tests passed!"


if __name__ == "__main__":
    test_csv_and_json_cleaning()
    test_fastapi_endpoints()
    run_evaluation_suite()
