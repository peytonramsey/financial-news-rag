"""Offline evaluation: retrieval quality, retrieval latency and the clarity gate.

No API keys and no LLM calls. Retrieval runs against a pinned snapshot of the
production index (see eval/snapshot.py) with the same embedding model and
Chroma settings as app.py. Writes eval/results/*.json and *.csv.

Usage:
    python eval/run_eval.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_loader import get_config  # noqa: E402
from eval.snapshot import REVISION, ensure_snapshot  # noqa: E402
from query_clarity import score_query_clarity  # noqa: E402

EVAL_DIR = ROOT / "eval"
RESULTS = EVAL_DIR / "results"
K = 5
LATENCY_REPEATS = 5


def load_vectorstore(data_dir: Path):
    """Load the snapshot's Chroma store exactly as app.load_vectorstore does."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    config = get_config()
    embeddings = HuggingFaceEmbeddings(
        model_name=config.get("models", "embedding_model"),
        model_kwargs={"device": "cpu"},
    )
    return Chroma(persist_directory=str(data_dir / "vectorstore"), embedding_function=embeddings)


def _summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "questions": n,
        "hit_at_1": sum(r["hit_at_1"] for r in rows) / n,
        f"hit_at_{K}": sum(r[f"hit_at_{K}"] for r in rows) / n,
        f"recall_at_{K}": sum(r[f"recall_at_{K}"] for r in rows) / n,
        "mrr": sum(r["reciprocal_rank"] for r in rows) / n,
    }


def retrieval_eval(vectorstore) -> dict:
    """Score each question: ranking metrics for answerable ones, grader verdict for all.

    The grader mirrors graph.py's grade_retrieval node: the best match's similarity
    (app.score_to_similarity) is compared with rag.retrieval_grade_min_similarity_pct.
    """
    import app

    min_sim = get_config().get("rag", "retrieval_grade_min_similarity_pct")
    questions = yaml.safe_load((EVAL_DIR / "retrieval_questions.yaml").read_text())["questions"]
    rows = []
    for q in questions:
        relevant = {r["url"] for r in q["relevant"]}
        results = vectorstore.similarity_search_with_score(q["question"], k=K)
        best_sim = app.score_to_similarity(min(s for _, s in results)) if results else 0.0
        # Several chunks can come from one article; rank by first appearance of each URL.
        ranked_urls: list[str] = []
        for doc, _ in results:
            url = doc.metadata.get("url", "")
            if url not in ranked_urls:
                ranked_urls.append(url)
        hits = [i for i, u in enumerate(ranked_urls) if u in relevant]
        answerable = bool(relevant)
        rows.append(
            {
                "id": q["id"],
                "set": q["set"],
                "question": q["question"],
                "n_relevant": len(relevant),
                "hit_at_1": int(bool(hits) and hits[0] == 0) if answerable else "",
                f"hit_at_{K}": int(bool(hits)) if answerable else "",
                f"recall_at_{K}": len(hits) / min(len(relevant), K) if answerable else "",
                "reciprocal_rank": (1 / (hits[0] + 1) if hits else 0.0) if answerable else "",
                "best_similarity_pct": round(best_sim, 1),
                "grade": "sufficient" if best_sim >= min_sim else "insufficient",
                "top_result": results[0][0].metadata.get("title", "") if results else "",
            }
        )
    by_set = {
        name: _summarize([r for r in rows if r["set"] == name])
        for name in ("direct", "paraphrased")
    }
    answerable_rows = [r for r in rows if r["set"] != "out_of_corpus"]
    ooc_rows = [r for r in rows if r["set"] == "out_of_corpus"]
    grader = {
        "threshold_pct": min_sim,
        "answerable_graded_sufficient": sum(r["grade"] == "sufficient" for r in answerable_rows)
        / len(answerable_rows),
        "out_of_corpus_graded_insufficient": sum(r["grade"] == "insufficient" for r in ooc_rows)
        / len(ooc_rows),
        "answerable_similarity_median": statistics.median(r["best_similarity_pct"] for r in answerable_rows),
        "out_of_corpus_similarity_median": statistics.median(r["best_similarity_pct"] for r in ooc_rows),
    }
    return {"summary": {"k": K, **by_set, "grader": grader}, "per_question": rows}


def latency_eval(vectorstore) -> dict:
    """Time query embedding + Chroma top-K search on CPU (warm model, repeated runs)."""
    questions = yaml.safe_load((EVAL_DIR / "retrieval_questions.yaml").read_text())["questions"]
    vectorstore.similarity_search_with_score("warm up", k=K)
    # Same questions as the quality eval, all three sets.
    times_ms = []
    for _ in range(LATENCY_REPEATS):
        for q in questions:
            start = time.perf_counter()
            vectorstore.similarity_search_with_score(q["question"], k=K)
            times_ms.append((time.perf_counter() - start) * 1000)
    times_ms.sort()
    return {
        "runs": len(times_ms),
        "p50_ms": statistics.median(times_ms),
        "p95_ms": times_ms[int(0.95 * len(times_ms)) - 1],
        "mean_ms": statistics.fmean(times_ms),
    }


def clarity_eval() -> dict:
    """Precision/recall of the clarity gate on the hand-labeled query set."""
    queries = yaml.safe_load((EVAL_DIR / "clarity_queries.yaml").read_text())["queries"]
    rows = []
    for q in queries:
        result = score_query_clarity(q["query"], has_history=q["has_history"])
        rows.append(
            {
                "query": q["query"],
                "has_history": q["has_history"],
                "label": q["label"],
                "score": result.score,
                "predicted": "clear" if result.is_clear else "vague",
            }
        )
    tp = sum(r["label"] == "vague" and r["predicted"] == "vague" for r in rows)
    fp = sum(r["label"] == "clear" and r["predicted"] == "vague" for r in rows)
    fn = sum(r["label"] == "vague" and r["predicted"] == "clear" for r in rows)
    tn = sum(r["label"] == "clear" and r["predicted"] == "clear" for r in rows)
    summary = {
        "queries": len(rows),
        "threshold": get_config().get("query_clarity", "min_score"),
        "accuracy": (tp + tn) / len(rows),
        "vague_precision": tp / (tp + fp) if tp + fp else None,
        "vague_recall": tp / (tp + fn) if tp + fn else None,
        "clear_questions_blocked": fp,
        "vague_questions_let_through": fn,
        "confusion": {"tp_vague": tp, "fp_vague": fp, "fn_vague": fn, "tn_clear": tn},
    }
    return {"summary": summary, "per_query": rows}


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run every evaluation and write results."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    data_dir = ensure_snapshot()
    vectorstore = load_vectorstore(data_dir)
    n_chunks = vectorstore._collection.count()

    retrieval = retrieval_eval(vectorstore)
    latency = latency_eval(vectorstore)
    clarity = clarity_eval()

    summary = {
        "snapshot_revision": REVISION,
        "index_chunks": n_chunks,
        "retrieval": retrieval["summary"],
        "retrieval_latency": latency,
        "clarity_gate": clarity["summary"],
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _write_csv(RESULTS / "retrieval_per_question.csv", retrieval["per_question"])
    _write_csv(RESULTS / "clarity_per_query.csv", clarity["per_query"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
