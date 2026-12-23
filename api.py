from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
import json
from rag import Retriever,answer

app=FastAPI(title="Knowledge Assistant")
retriever=Retriever(json.loads(Path(__file__).with_name("docs.json").read_text(encoding="utf-8")))

class Query(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    top_k:int=Field(default=3,ge=1,le=10)

@app.post("/query")
def query(q:Query):
    hits=retriever.search(q.question,q.top_k)
    return {"answer":answer(q.question,hits),"sources":hits}
