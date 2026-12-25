from ragas.llms import llm_factory
from ragas.metrics.collections import (Faithfulness,ContextPrecision,ContextRecall)

def build_ragas_evaluators(gemini_client, model_name):

    evaluator_llm = llm_factory(
        model_name,
        provider="google",
        client=gemini_client
    )
    return {
        "faithfulness": Faithfulness(
            llm=evaluator_llm
        ),
        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),
        "context_recall": ContextRecall(
            llm=evaluator_llm
        )
    }

async def evaluate_with_ragas(question,generated_answer,retrieved_contexts,expected_answer,evaluators):

    # Evaluate answer grounding.
    faithfulness_result = await evaluators[
        "faithfulness"
    ].ascore(
        user_input=question,
        response=generated_answer,
        retrieved_contexts=retrieved_contexts
    )

    # Evaluate retrieved context ranking.
    precision_result = await evaluators[
        "context_precision"
    ].ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=expected_answer
    )

    # Evaluate coverage of expected information.
    recall_result = await evaluators[
        "context_recall"
    ].ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=expected_answer
    )

    return {
        "ragas_faithfulness": faithfulness_result.value,
        "ragas_context_precision": precision_result.value,
        "ragas_context_recall": recall_result.value
    }
