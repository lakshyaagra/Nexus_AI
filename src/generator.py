import os
from google import genai
from dotenv import load_dotenv

load_dotenv(override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from environment variables")

client = genai.Client(api_key=API_KEY)


def generate_answer(question, context):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if not context or not context.strip():
        raise ValueError("Context cannot be empty")

    prompt = f"""
You are Nexus, an AI knowledge assistant.
Answer the user's question using the provided context.

Context:
{context}

User Question:
{question}

Provide a clear and understandable answer.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response")

    return response.text.strip()