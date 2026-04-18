import os
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

load_dotenv()

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Pinecone client
pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY"),
    environment=os.getenv("PINECONE_ENV")
)

index = pc.Index(os.getenv("INDEX_NAME"))

# HuggingFace API
HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL = os.getenv("HF_MODEL", "openai/gpt-oss-120b:fastest")
API_URL = "https://router.huggingface.co/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

def query_llm(prompt):
    if not HF_API_KEY:
        raise RuntimeError("Hugging Face API key is missing. Set HF_API_KEY in your .env file.")

    payload = {
        "model": HF_MODEL,
        "messages": [{"role": "user", "content": prompt}]
    }

    response = requests.post(API_URL, headers=headers, json=payload)
    raw_text = response.text.strip()

    if response.status_code != 200:
        message = raw_text or response.reason
        try:
            response_data = response.json()
            message = response_data.get('error', response_data)
        except ValueError:
            pass
        raise RuntimeError(f"Hugging Face API error: {response.status_code} {message}")

    try:
        response_data = response.json()
    except ValueError:
        raise RuntimeError(
            f"Unable to parse Hugging Face response as JSON: status={response.status_code} body={raw_text!r}"
        )

    if isinstance(response_data, dict):
        choices = response_data.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message") or {}
                if isinstance(message, dict) and "content" in message:
                    return message["content"]
                if "text" in first_choice:
                    return first_choice["text"]

        if "error" in response_data:
            raise RuntimeError(f"Hugging Face API error: {response_data['error']}")

    raise ValueError(f"Unexpected Hugging Face response format: {response_data}")


def get_answer(query):
    # Convert query to embedding
    query_vector = model.encode([query])[0]

    # Search Pinecone
    results = index.query(vector=query_vector.tolist(), top_k=3, include_metadata=True)

    context = " ".join([match['metadata']['text'] for match in results['matches']])

    prompt = f"""
    Answer based on context only:
    {context}

    Question: {query}
    """

    return query_llm(prompt)
