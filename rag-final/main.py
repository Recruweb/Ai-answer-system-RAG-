from fastapi import FastAPI
from rag_pipeline import get_answer

app = FastAPI()

@app.get("/")
def home():
    return {"message": "RAG API Running"}

@app.get("/ask")
def ask(query: str):
    answer = get_answer(query)
    return {"answer": answer}
