from fastapi import FastAPI
from pydantic import BaseModel
from rag.retriever import retrieve_and_answer

app = FastAPI()

class QueryRequest(BaseModel):
    question: str

@app.post("/query")
async def query(request: QueryRequest):
    answer = retrieve_and_answer(request.question)
    return {"question": request.question , "answer": answer}