import os
import json
import re
from dotenv import load_dotenv
from google import genai

load_dotenv()

class QueryTransformer:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from .env")

        if not model:
            raise ValueError("GEMINI_MODEL is missing from .env")

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate_queries(self, question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")

        prompt = f"""
You are a query transformation assistant for a
document-based RAG search system.

Your task is to improve retrieval, NOT answer the question.

Given the user's original question:

{question}

Generate:

1. One rewritten query:
   - Make the question clearer and more retrieval-friendly.
   - Preserve the original intent.
   - Use relevant technical terminology where appropriate.

2. Two alternative queries:
   - Express the same information need from different perspectives.
   - Use different wording or terminology.
   - Do not introduce unrelated topics.
   - Do not invent assumptions or facts.

Return ONLY valid JSON in this exact structure:

{{
    "rewritten_query": "one rewritten query",
    "alternative_queries": [
        "alternative query one",
        "alternative query two"
    ]
}}

Do not provide an answer or explanations.
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response")

        # Remove optional Markdown JSON fences
        raw_response = response.text.strip()

        raw_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_response
        )

        data = json.loads(raw_response)

        rewritten_query = data.get("rewritten_query")
        alternatives = data.get("alternative_queries")

        if not isinstance(rewritten_query, str) or not rewritten_query.strip():
            raise ValueError("Invalid rewritten_query in Gemini response")

        if not isinstance(alternatives, list):
            raise ValueError("Invalid alternative_queries in Gemini response")

        if not all(
            isinstance(query, str) and query.strip()
            for query in alternatives
        ):
            raise ValueError("Alternative queries must be non-empty strings")

        # Keep at most two alternatives
        alternatives = alternatives[:2]

        return {
            "rewritten_query": rewritten_query.strip(),
            "alternative_queries": [
                query.strip() for query in alternatives
            ]
        }
