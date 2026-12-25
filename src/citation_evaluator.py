CITATION_EXTRACTION_PROMPT = """
You are evaluating citations in a RAG answer.

Extract every factual claim and the citation IDs
attached to that claim.

Generated answer:
{answer}

Instructions:

1. Break the answer into individual factual claims.
2. Associate each claim with its nearby citations.
3. A claim may have multiple citations.
4. If a factual claim has no citation, use an empty list.
5. Ignore non-factual conversational statements.
6. Do not invent citation IDs.

Return ONLY valid JSON:

{{
  "claims": [
    {{
      "claim": "factual claim",
      "citations": ["S1", "S2"]
    }}
  ]
}}
"""

CITATION_SUPPORT_PROMPT = """
You are evaluating citation correctness in a RAG system.

Claim:
{claim}

Cited source contents:
{sources}

Determine whether the cited sources provide
sufficient evidence to support the claim.

Instructions:

1. Evaluate only the supplied source contents.
2. Do not use external knowledge.
3. A citation is supportive only if its content
   provides evidence for the claim.
4. If the sources partially support the claim,
   explain what is missing.
5. If the sources contradict the claim,
   mark it unsupported.

Return ONLY valid JSON:

{{
  "supported": true,
  "reason": "explanation"
}}
"""

def calculate_citation_precision(claim_evaluations):

    if not claim_evaluations:
        return 0.0

    total_citations = 0
    supported_citations = 0

    for item in claim_evaluations:
        for citation in item["citations"]:
            total_citations += 1
            if citation["supported"] is True:
                supported_citations += 1

    if total_citations == 0:
        return 0.0

    return supported_citations / total_citations


def calculate_citation_recall(expected_source_pages,cited_source_pages):

    expected = set(expected_source_pages)
    cited = set(cited_source_pages)

    if not expected:
        return 0.0

    relevant_cited = expected.intersection(cited)
    return len(relevant_cited) / len(expected)
