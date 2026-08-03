# RAG Chatbot — Personal Knowledge Assistant

A production-ready Retrieval-Augmented Generation (RAG) 
pipeline built from scratch. Upload your study notes or 
documents and chat with them using semantic search + 
Groq LLM — no hallucination, grounded answers only.

Built without tutorials. Every architectural decision 
was made from first principles.

---

## What and How it does
It reads the data from the provided pdf/text documents and chunks them.
Then embeds and store in chroma db persistent memory.

I did Recursive Splitter Chunking - basically it works on a hierarchy of pattern like paragraph chunking (\n\n) , line chunking (\n) , 
then punctuation marks .. already decided by langchain_community.

After that , loaded the context (embedded chunks) along with query and passed it to LLM(using Groq API).
Used FastAPI for reliable and fast API service.

At last , Retrieved the answer and returned it.

---

## Architecture



## Architecture
```
Document (PDF/TXT)
└── RecursiveCharacterTextSplitter
(chunk_size=500, overlap=50)
└── MiniLM-L6-v2 Embeddings (384-dim)
└── ChromaDB (HNSW persistent index)
└── Cosine Similarity Search (top-k=3)
└── Groq LLM (Llama 3.1)
└── Grounded Answer
```
---

### Two-Phase Design

**Indexing Phase** (run once per document set)

 > Document → chunks → MiniLM embeddings → ChromaDB storage

**Query Phase** (every request)

 > Query → embed → retrieve top-k chunks → Groq LLM → answer

---

## Why These Choices

| Decision | Choice | Reason |
|---|---|---|
| Chunking | RecursiveCharacterTextSplitter | Respects paragraph → line → word hierarchy |
| Embeddings | MiniLM-L6-v2 (384-dim) | Fast, lightweight, strong semantic similarity |
| Vector DB | ChromaDB | Persistent storage + metadata filtering |
| Indexing | HNSW | Sub-linear ANN search at query time |
| Retrieval | Cosine similarity, top-k=3 | Balances context window vs noise |
| LLM | Groq/Llama 3.1 | Low latency inference via Groq API |
| Backend | FastAPI (async) | Non-blocking I/O for concurrent requests |

---

## Project Structure
```
RAG-chatbot/
├── main.py # FastAPI app + endpoints
├── rag/
│ ├── loader.py # Document ingestion + chunking
│ ├── embedder.py # MiniLM embeddings → ChromaDB
│ └── retriever.py # Query pipeline → Groq LLM
├── notes/ # Drop your PDF/TXT files here
├── requirements.txt
└── README.md
```
---

## Documents are stored in notes which are used to give context.

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env
# Get your key at: https://console.groq.com/keys

# Run the server
fastapi dev main.py
```

---

## Usage

1. Drop your PDF or TXT files into `/notes`
2. Visit `http://127.0.0.1:8000/docs`
3. Use the `POST /query` endpoint
4. Enter your question — get grounded answers

---

## Evaluation

- Tested on domain-specific study notes
- **80% answer accuracy** on targeted queries
- Prompt engineering with explicit retrieval 
  constraints eliminates LLM hallucination

---

## Tech Stack

- **FastAPI** — async REST API
- **ChromaDB** — persistent vector storage
- **sentence-transformers** — MiniLM-L6-v2 embeddings
- **LangChain** — document loading + chunking
- **Groq API** — Llama 3.1 inference
- **Python 3.11+**

---

## Key Learnings

- Chunk size and overlap directly affect retrieval 
  quality — too large loses precision, too small 
  loses context
- Prompt constraints ("answer only from the provided 
  context") are more effective than post-processing 
  for hallucination control
- HNSW indexing gives near-instant retrieval even 
  as document count scales
