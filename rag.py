import os, requests, json

from dotenv import load_dotenv 
load_dotenv()

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

from tqdm import tqdm

# configuracion del modelo y la base de datos
PDF_PATH = "./mnt/data/Ficha-Tecnica-S-1000-RR.pdf"
CHROMA_DIR = "./chroma_db"
EMB_MODEL_NAME = "all-MiniLM-L6-v2" 
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") 
if GROQ_API_KEY:
    GROQ_API_KEY = GROQ_API_KEY.strip('\'"')
GROQ_BASE = "https://api.groq.com/openai/v1"   # OpenAI-compatible base
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant") 


#iniciamos con la extracion del pdf  Loader: extrae texto del pdf

def load_pdf_text(path: str) -> str:
    """Extrae todo el texto de un PDF usando pypdf."""
    # 1. Cargar el PDF
    reader = PdfReader(path)

    # 2. Extraer el texto de todas las páginas
    full_text = ""
    for page in tqdm(reader.pages, desc="Extrayendo texto de PDF"):
    
    # Usamos .extract_text() para obtener el contenido de cada página
        full_text += page.extract_text() or ""
        
    return full_text


# Chunker simple (caracteres -> tokens aproximados)
def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    i = 0
    L = len(text)
    while i < L:
        chunk = text[i:i+chunk_size]
        chunks.append(chunk.strip())
        i += chunk_size - overlap
    return [c for c in chunks if len(c) > 30]



# Almacenamiento y consulta en ChromaDB , usamos tranformers para embeddings
class Store:
    def __init__(self):
        # 1. Inicializamos el SentenceTransformer
        self.embedder = SentenceTransformer(EMB_MODEL_NAME)
        
        # 2. Inicializamos el cliente persistente de ChromaDB 
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        
        # 3. Creamos o cargamos la colección.
        self.collection = self.client.get_or_create_collection(
            name="moto_s1000rr", 
            metadata={"hnsw:space": "cosine"}
        )

    def ingest(self, texts, ids=None):
        # Usamos self.embedder para convertir textos a embeddings
        embs = self.embedder.encode(texts, show_progress_bar=True).tolist()
        if ids is None:
            ids = [f"chunk_{i}" for i in range(len(texts))]
        
        # Guardamos en la colección.
        self.collection.add(ids=ids, documents=texts, embeddings=embs)


    def query(self, q, k=4):
        # Usamos self.embedder para convertir la consulta a embedding
        q_emb = self.embedder.encode([q]).tolist()[0]
        
        # Buscamos en la colección usando el embedding de la consulta
        res = self.collection.query(query_embeddings=[q_emb], n_results=k)
        return res


store = Store()


# pipeline: extraccion del chunk -> incrustamos  -> almacenamos

def build_index(reload=False):
    # Si la colección existe y no se vuelve a cargar, se asume que está lista
    try:
        if store.col is not None and not reload:
            return
    except Exception:
        pass
    text = load_pdf_text(PDF_PATH)
    chunks = chunk_text(text)
    ids = [f"pdf_chunk_{i}" for i in range(len(chunks))]
    store.ingest(chunks, ids=ids)
    return len(chunks)


# llamamos al llm de grok y la informacion la enviamos la respuesta

def call_groq_system(system_prompt, user_message_content):
    # 1. Verifica la clave
    if not GROQ_API_KEY:
        raise EnvironmentError("GROQ_API_KEY no está configurada.")

    # 2. Definimos el endpoint completo
    url = f"{GROQ_BASE}/chat/completions" 

    # 3. Definimos los encabezados
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}", 
        "Content-Type": "application/json"
    }

    # 4. Definimos el cuerpo de la solicitud:  'content' es una cadena de texto
    data = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message_content} 
        ]
    }
    print("\n--- JSON DATA TO GROQ ---\n")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    print("\n-------------------------\n")

    # 5. Realiza la solicitud
    r = requests.post(url, headers=headers, json=data)

    # === DEPURACIÓN CRÍTICA: Imprimir el error de Groq ===
    if r.status_code != 200:
        print("\n--- GROQ ERROR RESPONSE BODY (LEYENDO JSON DE GROQ) ---\n")
        # Intentamos imprimir el JSON de error
        try:
            error_data = r.json()
            print(json.dumps(error_data, indent=2, ensure_ascii=False))
        except:
            # Si no es JSON, imprimimos el texto sin procesar
            print(r.text)
        print("\n------------------------------------------------------\n")
    # =======================================================
    
    # 6. Verifica el estado
    r.raise_for_status()

    # 7. Devuelve la respuesta
    return r.json()['choices'][0]['message']['content']


# Funcion de pregunta y respuesta.

def answer_question(query: str, top_k: int = 4):
    build_index()  # idempotencia para que todos los llamados funcionen igual
    
    res = store.query(query, k=top_k)
    docs = res.get("documents", [[]])[0]
    ids = res.get("ids", [[]])[0]

  # Contexto de construcción (concatenar pero mantener los identificadores de los fragmentos)
    context_text = "\n\n".join([f"[{ids[i]}]\n{docs[i]}" for i in range(len(docs))])

    system_prompt = (
        "Eres un asistente que responde usando SOLO la información provista en CONTEXT. "
        "Si la respuesta no está en el contexto, di 'No tengo suficiente información en el documento.' "
        "Resume y responde de forma concisa, cita los indices de chunk que usaste."
        "Manten un lenguaje amigable y profesional en todo momento."
        "Responde siempre en lenguaje español."
    )

    user_message_content = (
        f"CONTEXT:\n{context_text}\n\n---\n"
        f"Pregunta: {query}\n"
        "Responde y al final lista los chunk ids usados."
    )


    answer = call_groq_system(system_prompt, user_message_content)
    return {"answer": answer, "context_used": ids}