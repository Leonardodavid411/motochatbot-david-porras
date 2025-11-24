from fastapi import FastAPI
from pydantic import BaseModel
from rag import answer_question, build_index

app = FastAPI(nombre= "ChatBot david")

class Q(BaseModel):
    question: str

@app.on_event("startup")
def inicio():
    build_index()  # iniciamos la aplicacion

@app.get("/health")
def ayuda():
    return {"mensaje": "Bienvenido al ChatBot de David, Usa el endpoint /puedes preguntar lo que desees sobre la moto mas famosa de BMW la s100rr."}

# Endpoint para hacer preguntas

@app.post("/ask")
def ask(q: Q):
    out = answer_question(q.question)
    return {"answer": out["answer"], "context": out["context_used"]}