import time
from typing import Callable, Any

class AdvancedRAGPipeline:

    def __init__(self,multi_query_retriever: Callable,reranker: Callable,mmr_selector: Callable,context_packer: Callable,generator: Callable,
                citation_validator: Callable,retrieval_gate: Callable,answer_grounding: Callable,):
        
        self.multi_query_retriever = multi_query_retriever
        self.reranker = reranker
        self.mmr_selector = mmr_selector
        self.context_packer = context_packer
        self.generator = generator
        self.citation_validator = citation_validator
        self.retrieval_gate = retrieval_gate
        self.answer_grounding = answer_grounding

    def run(self,question: str,max_context_tokens: int = 2000,retrieval_top_k: int = 20,
            rerank_top_k: int = 10,final_top_k: int = 5,) -> dict:

        if not question or not question.strip():
            return {
                "status": "abstained",
                "answer": "Please provide a valid question.",
                "citations": [],
            }

        question = question.strip()

        try:
            # STEP 1: Multi-query hybrid retrieval
            start = time.perf_counter()
            retrieval_output = self.multi_query_retriever(
                question,
                retrieval_top_k
            )
            retrieval_time = time.perf_counter() - start

            candidates = retrieval_output["results"]

            if not candidates:
                return {
                    "status": "abstained",
                    "answer": "I could not find relevant information.",
                    "citations": [],
                }

            # STEP 2: Retrieval gating
            # This must use the original retrieval evidence,
            # not RRF, reranker or MMR scores.
            gate = self.retrieval_gate(question, candidates)

            if not gate["allowed"]:
                return {
                    "status": "abstained",
                    "answer": "I could not find sufficient supporting evidence.",
                    "citations": [],
                    "reason": gate.get("reason"),
                }

            # STEP 3: Cross-Encoder reranking
            start = time.perf_counter()
            reranked_chunks = self.reranker(
                question,
                candidates,
                rerank_top_k
            )
            rerank_time = time.perf_counter() - start

            if not reranked_chunks:
                return {
                    "status": "abstained",
                    "answer": "No suitable evidence was found.",
                    "citations": [],
                }

            # STEP 4: MMR selection
            start = time.perf_counter()
            selected_chunks = self.mmr_selector(
                question,
                reranked_chunks,
                final_top_k
            )
            mmr_time = time.perf_counter() - start

            # STEP 5: Token-aware context packing
            start = time.perf_counter()
            packed = self.context_packer(
                selected_chunks,
                max_context_tokens
            )
            packing_time = time.perf_counter() - start

            context = packed["context"]
            source_mapping = packed["sources"]

            if not context.strip():
                return {
                    "status": "abstained",
                    "answer": "No evidence could fit into the context.",
                    "citations": [],
                }

            # STEP 6: Grounded answer generation
            start = time.perf_counter()
            answer = self.generator(
                question,
                context
            )
            generation_time = time.perf_counter() - start

            # STEP 7: Citation validation
            citation_result = self.citation_validator(
                answer,
                source_mapping
            )

            if not citation_result["valid"]:
                return {
                    "status": "citation_error",
                    "answer": answer,
                    "citations": [],
                    "reason": "The generated citations could not be validated.",
                }

            # STEP 8: Final grounding decision
            grounding_result = self.answer_grounding(
                question,
                answer,
                selected_chunks
            )

            def _chunk_id(chunk):
                return chunk.get("id") or chunk.get("chunk_id")

            return {
                "status": grounding_result["status"],
                "answer": answer,
                "citations": citation_result.get("citations", []),
                "sources": source_mapping,
                "queries": retrieval_output.get("queries", {}),
                # --- Added for evaluation_runner contract ---
                "retrieved_chunk_ids": [
                    cid for cid in (_chunk_id(c) for c in candidates) if cid is not None
                ],
                "reranked_chunk_ids": [
                    cid for cid in (_chunk_id(c) for c in reranked_chunks) if cid is not None
                ],
                "mmr_chunk_ids": [
                    cid for cid in (_chunk_id(c) for c in selected_chunks) if cid is not None
                ],
                "packed_chunk_ids": [
                    cid for cid in (_chunk_id(c) for c in packed.get("chunks", [])) if cid is not None
                ],
                "packed_context": context,
                "retrieved_count": len(candidates),
                "reranked_count": len(reranked_chunks),
                "selected_count": len(selected_chunks),
                "packed_count": len(packed.get("chunks", [])),
                "timings": {
                    "retrieval_sec": round(retrieval_time, 3),
                    "rerank_sec": round(rerank_time, 3),
                    "mmr_sec": round(mmr_time, 3),
                    "packing_sec": round(packing_time, 3),
                    "generation_sec": round(generation_time, 3),
                },
            }

        except Exception as error:
            # Log the full exception in your application logger.
            # Avoid exposing internal error details to the user.
            return {
                "status": "error",
                "answer": "Something went wrong while processing your question.",
                "citations": [],
                "reason": str(error),
            }