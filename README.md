Título: Asistente Conversacional Chat bot David con RAG para Ficha Técnica BMW S 1000 RR.

Objetivo: Implementación de una arquitectura RAG para responder preguntas sobre la ficha técnica de la BMW S 1000 RR utilizando embeddings locales y el modelo generativo de Groq.


RAG Core:

Vector Database: ChromaDB (Usado para indexación y recuperación vectorial de los chunks del documento).

Embedding Model: all-MiniLM-L6-v2 (Modelo local usado para convertir el texto en vectores).

LLM Provider: Groq (Usado para la generación de la respuesta contextualizada).

Modelo LLM: llama-3.1-8b-instant.

API: FastAPI Usado para exponer el endpoint REST /ask   :  http://localhost:8000/docs.



Prerrequisitos 

Lista lo que necesita el usuario:

Python 3.9+ (o la versión que uses).

Un API Key de Groq (las variables de entorno en el .evn).

Instalar las dependencias de requirements.txt.


Ejecucion:

- Clonar el repositorio o descomprimir el archivo zip 
- crear entorno virtual

python -m venv .venv
source .venv/bin/activate

- pip install -r requirements.txt

- uvicorn app:app --reload --port 8000

  http://localhost:8000/docs.


Ejm forma de pregunta: 

{
  "question": "¿Cuantos caballos de potencia tiene la BMW s1000rr y a cuantas RPM?"
}