# RAG Chatbot
This project is a RAG Chatbot.

## What and How it does
It reads the data from the provided pdf/text documents and chunks them.
Then embeds and store in chroma db persistent memory.

I did Recursive Splitter Chunking - basically it works on a hierarchy of pattern like paragraph chunking (\n\n) , line chunking (\n) , 
then punctuation marks .. already decided by langchain_community.

After that , loaded the context (embedded chunks) along with query and passed it to LLM(using Groq API).
Used FastAPI for reliable and fast API service.

At last , Retrieved the answer and returned it.

## Architecture

```
rag chatbot/
├── main.py          # FastAPI app
├── rag/
│   ├── loader.py    # Load and chunk documents
│   ├── embedder.py  # Embed chunks, store in ChromaDB
│   └── retriever.py # Query ChromaDB, call Groq
├── notes/           # Your study notes (txt or pdf)
├── requirements.txt
└── README.md
```

### Phase 1 — Indexing (runs once)
Documents (PDF/TXT) → Recursive chunking (500 tokens, 50 overlap) 
→ MiniLM-L6-v2 embeddings (384-dim) 
→ ChromaDB persistent storage (HNSW indexing)

### Phase 2 — Query (runs every request)
User query 
→ HyDE: LLM generates hypothetical answer 
→ Embed hypothetical answer (MiniLM) 
→ ChromaDB retrieval (top 10, cosine similarity) 
→ Cross-encoder re-ranking (top 3) 
→ Prompt engineering with retrieval constraints 
→ Groq LLM (llama-3.3-70b) 
→ Answer
----

## Advanced RAG Techniques

### HyDE — Hypothetical Document Embeddings
Instead of embedding the raw query, ask LLM to generate 
a hypothetical answer first, then embed that.

Standard RAG: embed(query) → ChromaDB search
HyDE RAG: LLM(query) → hypothetical answer → 
embed(answer) → ChromaDB search

Result: better semantic match between query and documents.

### Cross-Encoder Re-Ranking
After HyDE retrieval (top 10), cross-encoder re-ranks 
by processing query and each chunk together — not 
independently like cosine similarity.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2

Full pipeline:
```
Query → HyDE → embed → ChromaDB (top 10) → 
re-rank → top 3 → LLM → answer
```
---

## Documents are stored in notes which are used to give context.

## Tech Stack

- FastAPI — async API backend
- ChromaDB — vector storage with HNSW indexing
- MiniLM-L6-v2 — sentence embeddings (384-dim)
- CrossEncoder ms-marco-MiniLM-L-6-v2 — re-ranking
- Groq API (llama-3.3-70b) — LLM inference
- LangChain — document loading and chunking

## Setup & Installation
    : Install requirements run ```pip install -r requirements.txt```
    : Get an API key from Groq, visit https://console.groq.com/keys
    : Enable your preferred model under Organization Limits at https://console.groq.com/settings/limits
    : Create a .env file with:
        GROQ_API_KEY=your_api_key_here
        GROQ_MODEL=llama-3.3-70b-versatile  # or any active model enabled in your Groq console
    : Thats it , run ``` fastapi dev main.py ``` 

## Verify 
    : visit 127.0.0.1:8000/docs
    : Check the post query 
    : Update the query and execute the task
    : Here we go 


## Update - Running with Docker

    : Build the image:
        ``` docker build -t rag-chatbot . ```

    : Run the container:
        ``` docker run -p 8000:8000 --env-file .env rag-chatbot ```

    Access at http://localhost:8000/docs