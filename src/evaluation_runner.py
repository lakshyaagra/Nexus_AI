import json
from pathlib import Path
from datetime import datetime, timezone

from src.evaluation_dataset import load_golden_dataset
from src.retrieval_metrics import (precision_at_k,recall_at_k,reciprocal_rank,get_relevant_chunk_ids)
from src.failure_analyzer import (analyze_failure,diagnose_context_selection,analyze_abstention)
from src.advanced_rag_pipeline import AdvancedRAGPipeline

def run_nexus_for_evaluation(question: str, pipeline: AdvancedRAGPipeline) -> dict:

    result = pipeline.run(question)
    return {
        "answer": result.get("answer", ""),
        "retrieved_chunk_ids": result.get("retrieved_chunk_ids", []),
        "packed_chunk_ids": result.get("packed_chunk_ids", []),
        "packed_context": result.get("packed_context", ""),
        "citations": result.get("citations", []),
        "final_status": result.get("status", "error"),
        "trace": {
            "rewritten_queries": result.get("queries", {}),
            "reranked_chunk_ids": result.get("reranked_chunk_ids", []),
            "mmr_chunk_ids": result.get("mmr_chunk_ids", []),
            "timings": result.get("timings", {}),
        },
    }

def evaluate_dataset(run_pipeline,all_chunks,evaluate_answer,evaluate_citations,evaluate_ragas=None,k=5):

    records = load_golden_dataset()
    question_results = []

    for record in records:
        question = record["question"]
        print(f"Evaluating: {record['id']}")

        # 1. Run existing Nexus pipeline
        output = run_pipeline(question)
        metrics = {}

        # 2. Retrieval evaluation
        if record["is_answerable"]:
            relevant_ids = get_relevant_chunk_ids(record,all_chunks)
            retrieved_ids = output["retrieved_chunk_ids"]
            metrics["retrieval_precision"] = precision_at_k(retrieved_ids,relevant_ids,k)
            metrics["retrieval_recall"] = recall_at_k(retrieved_ids,relevant_ids,k)
            metrics["mrr"] = reciprocal_rank(retrieved_ids,relevant_ids)

        else:
            metrics["retrieval_precision"] = None
            metrics["retrieval_recall"] = None
            metrics["mrr"] = None

        # 3. Answer and citation evaluation
        if record["is_answerable"]:
            answer_metrics = evaluate_answer(record,output)
            citation_metrics = evaluate_citations(record,output)

            metrics.update(answer_metrics)
            metrics.update(citation_metrics)

            # 4. Optional RAGAS evaluation
            if evaluate_ragas is not None:
                ragas_metrics = evaluate_ragas(record,output)
                metrics.update(ragas_metrics)

        # 5. Abstention failure evaluation
        abstention_analysis = analyze_abstention(
            record["is_answerable"],
            output["final_status"]
        )

        # 6. Failure analysis
        failures = analyze_failure(metrics)

        # 7. Context selection diagnosis
        context_diagnosis = None
        if record["is_answerable"]:
            relevant_found = set(relevant_ids) & set(
                output["retrieved_chunk_ids"]
            )

            relevant_preserved = set(relevant_ids) & set(
                output["packed_chunk_ids"]
            )

            context_diagnosis = diagnose_context_selection(
                len(relevant_found),
                len(relevant_preserved)
            )

        # 8. Store question-level result
        question_results.append({
            "id": record["id"],
            "question": question,
            "answer": output["answer"],
            "final_status": output["final_status"],
            "metrics": metrics,
            "failures": failures,
            "abstention_analysis": abstention_analysis,
            "context_diagnosis": context_diagnosis,
            "trace": output.get("trace", {})
        })
    return question_results


def calculate_aggregate_metrics(question_results):

    metric_names = set()

    for result in question_results:
        metric_names.update(
            result["metrics"].keys()
        )

    aggregate = {}
    for name in metric_names:
        values = [
            result["metrics"].get(name)
            for result in question_results
        ]
        values = [
            value for value in values
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        ]
        if values:
            aggregate[name] = round(
                sum(values) / len(values),
                4
            )
        else:
            aggregate[name] = None

    return aggregate

def save_evaluation_report(question_results,pipeline_version="v1"):

    aggregate = calculate_aggregate_metrics(
        question_results
    )
    report = {
        "run_id": datetime.now(
            timezone.utc
        ).strftime("evaluation_%Y%m%d_%H%M%S"),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "pipeline_version": pipeline_version,
        "dataset_size": len(question_results),
        "aggregate_metrics": aggregate,
        "question_results": question_results
    }

    output_dir = Path("data/evaluation_results")
    output_dir.mkdir(parents=True,exist_ok=True)
    output_file = output_dir / f"{report['run_id']}.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report,file,indent=4,ensure_ascii=False)

    print(f"Evaluation report saved: {output_file}")
    return report

def compare_reports(baseline, current):

    old_metrics = baseline["aggregate_metrics"]
    new_metrics = current["aggregate_metrics"]
    comparison = {}

    for metric in old_metrics:
        old_value = old_metrics[metric]
        new_value = new_metrics.get(metric)
        if old_value is None or new_value is None:
            continue
        comparison[metric] = {
            "baseline": old_value,
            "current": new_value,
            "change": round(
                new_value - old_value,
                4
            )
        }
    return comparison

import os
from dotenv import load_dotenv
from google import genai

from src.answer_evaluator import evaluate_rag_answer
from src.bm25_retriever import BM25Retriever
from src.context_packer import ContextPacker
from src.generator import evaluator_generate
from src.hybrid_retriever import HybridRetriever
from src.mmr_selector import MMRSelector
from src.multi_query_retreiver import MultiQueryRetriever
from src.rag_pipeline import build_advanced_pipeline
from src.reranker import CrossEncoderReranker
from src.retriever import NexusRetriever
from src.vector_store import NexusVectorStore


def answer_adapter(record: dict, output: dict) -> dict:
    eval_result = evaluate_rag_answer(
        question=record["question"],
        context=output["packed_context"],
        expected_answer=record["expected_answer"],
        generated_answer=output["answer"],
        evaluator_generate=evaluator_generate,
    )
    return {
        "faithfulness": eval_result["faithfulness"],
        "answer_correctness": eval_result["correctness"],
    }


def citation_adapter(record: dict, output: dict) -> dict:
    # Placeholder until you wire your Day 24 citation evaluator here
    return {
        "citation_precision": None,
        "citation_recall": None,
    }


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")

    # 1. Load all indexed chunks using your existing NexusVectorStore
    store = NexusVectorStore()
    all_chunks = store.get_all_chunks()

    if not all_chunks:
        print("No chunks found in NexusVectorStore. Upload and index PDFs first.")
        raise SystemExit(1)

    print(f"Loaded {len(all_chunks)} chunks from NexusVectorStore.")

    # 2. Build the exact same retrieval -> rerank -> MMR -> pack stack as app.py
    bm25_retriever = BM25Retriever(all_chunks)
    hybrid_retriever = HybridRetriever(
        dense_retriever=NexusRetriever(),
        bm25_retriever=bm25_retriever,
        rank_constant=60,
    )
    multi_query_retriever = MultiQueryRetriever(
        hybrid_retriever=hybrid_retriever,
        rank_constant=60,
    )
    reranker = CrossEncoderReranker()
    mmr_selector = MMRSelector()

    client = genai.Client(api_key=api_key)

    def count_gemini_tokens(text):
        if not text:
            return 0
        response = client.models.count_tokens(model=model, contents=text)
        return response.total_tokens

    context_packer = ContextPacker(token_counter=count_gemini_tokens)

    # 3. Reuse your existing build_advanced_pipeline helper
    pipeline = build_advanced_pipeline(
        multi_query_retriever=multi_query_retriever,
        reranker=reranker,
        mmr_selector=mmr_selector,
        context_packer=context_packer,
    )

    run_pipeline = lambda q: run_nexus_for_evaluation(q, pipeline)

    # 4. Run evaluation & save report
    print("Starting evaluation...")
    results = evaluate_dataset(
        run_pipeline=run_pipeline,
        all_chunks=all_chunks,
        evaluate_answer=answer_adapter,
        evaluate_citations=citation_adapter,
        evaluate_ragas=None,
        k=5,
    )
    print("Total evaluated:", len(results))
    report = save_evaluation_report(results, pipeline_version="v1")
    print("Aggregate:", report["aggregate_metrics"])