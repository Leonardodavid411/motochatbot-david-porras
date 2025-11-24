Arquitectura  ChatBot  - David porras

Usuario --> ingresa al endpoind tipo POST y realiza una pregunta sobre la moto.

Sistema de pregunta y respuesta:

- embeddings pregunta (sentence-transformers)
- búsqueda top-k en Chroma local
- construye prompt con CONTEXT (chunks)
- llama LLM Groq vía endpoint (Grok_cloud llm llma3)
- devuelve {respuesta, contexto o pensamiento}

Componentes:

- FastAPI: expone API con el respectivo endpoint
- rag.py: ingesta de informacion, indexacion, recuperancion de informacion, llamda del LLM
- Chroma: Base de dados vectorial de manera local
- sentence-transformers: embeddings locales


Escalado a futuro:

- A futuro yo usaria mas una arquitectura de agentes para este tipo de procesos usando los frameworks mas actuales como Crewai, langchain o el mas actual el cual me gustaria explorar mas para este tipo de soluciones protocolo A2A el cual se lanzo hace muuy poco a principios de año.

- Cambiaria Chroma por managed (Pinecone) y ejecutar embeddings en microservicio asíncrono.

- Cache de respuestas y métricas por Redis o firebase.


Limitaciones:

- Embeddings locales no son multimodales son estaticos.

- la ventana de contexto es muy limitada , se puede cortar por chunks mas largos, pero en estos casos recomendaria crear un sistema de memorias a media o largo plazo o tener una persistencia con un Archivo espejo en cada iteracion del chat.

- El modelo de Groq es simple.


Integraciones para web o WhatsApp:

- Web: Para el caso de web lo mas facil es realizarlo desde frontend el cual este alojado en un host y este a su vez realice un llamado al endpoint de mi back-end.

- WhatsApp: se podria usar un webhook + forwardar que envia a mi endpoit de preguntas.


Monitoreo:
- Logs dentro de la aplicion o los errores que retorne el LLM.