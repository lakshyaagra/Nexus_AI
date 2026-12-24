import json
from src.generator import evaluator_generate

FAITHFULNESS_PROMPT = """
You are an evaluator for a Retrieval-Augmented Generation system.

Your task is to evaluate whether the generated answer
is supported by the retrieved context.

Retrieved context:
{context}

Generated answer:
{answer}

Instructions:

1. Break the answer into individual factual claims.
2. Evaluate each claim independently.
3. Mark supported=true only when the context
   provides sufficient evidence for that claim.
4. If the claim is not supported or contradicts
   the context, mark supported=false.
5. Do not use your external knowledge.
6. Do not assume missing information.
7. Ignore conversational phrases that make no factual claim.

Return ONLY valid JSON in this structure:

{{
  "claims": [
    {{
      "claim": "individual factual claim",
      "supported": true,
      "reason": "evidence-based explanation"
    }}
  ]
}}
"""

CORRECTNESS_PROMPT = """
You are an evaluator for a Retrieval-Augmented Generation system.

Evaluate whether the generated answer correctly answers
the user's question compared with the reference answer.

User question:
{question}

Reference answer:
{expected_answer}

Generated answer:
{generated_answer}

Instructions:

1. Compare the factual meaning of both answers.
2. Check whether the generated answer includes
   the important information in the reference.
3. Identify incorrect or contradictory statements.
4. Do not require identical wording.
5. Do not reward unrelated extra information.
6. If the answer is incomplete, reduce the score.
7. Do not invent facts.

Return ONLY valid JSON:

{{
  "correctness_score": 0.0,
  "reason": "explain the evaluation",
  "missing_information": [],
  "incorrect_information": []
}}

The score must be between 0 and 1.
"""

def calculate_faithfulness(claims):

    if not claims:
        return 0.0

    supported_count = sum(
        1 for claim in claims
        if claim["supported"] is True
    )
    return supported_count / len(claims)

def evaluate_faithfulness(answer,context,evaluator_generate=evaluator_generate):

    prompt = FAITHFULNESS_PROMPT.format(
        context=context,
        answer=answer
    )

    response_text = evaluator_generate(prompt)
    result = json.loads(response_text)
    claims = result["claims"]
    score = calculate_faithfulness(claims)

    return {
        "claims": claims,
        "faithfulness_score": score
    }

def evaluate_answer_correctness(question,expected_answer,generated_answer,evaluator_generate=evaluator_generate):

    prompt = CORRECTNESS_PROMPT.format(
        question=question,
        expected_answer=expected_answer,
        generated_answer=generated_answer
    )

    response_text = evaluator_generate(prompt)
    result = json.loads(response_text)
    score = float(result["correctness_score"])

    if not 0.0 <= score <= 1.0:
        raise ValueError(
            "Correctness score must be between 0 and 1"
        )
        
    result["correctness_score"] = score
    return result


def evaluate_rag_answer(question,context,expected_answer,generated_answer,evaluator_generate=evaluator_generate):
    faithfulness = evaluate_faithfulness(
        answer=generated_answer,
        context=context,
        evaluator_generate=evaluator_generate
    )
    correctness = evaluate_answer_correctness(
        question=question,
        expected_answer=expected_answer,
        generated_answer=generated_answer,
        evaluator_generate=evaluator_generate
    )
    return {
        "faithfulness": faithfulness["faithfulness_score"],
        "correctness": correctness["correctness_score"],
        "claims": faithfulness["claims"],
        "correctness_reason": correctness["reason"],
        "missing_information": correctness.get(
            "missing_information", []
        ),
        "incorrect_information": correctness.get(
            "incorrect_information", []
        )
    }
