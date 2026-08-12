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
rag chatbot/
├── main.py          # FastAPI app
├── rag/
│   ├── loader.py    # Load and chunk documents
│   ├── embedder.py  # Embed chunks, store in ChromaDB
│   └── retriever.py # Query ChromaDB, call Groq
├── notes/           # Your study notes (txt or pdf)
├── requirements.txt
└── README.md

### Indexing Phase
 Embedding and Storing the data in chunks
 Each Chunking is linked with a Id for ease

 > Document → chunks → embeddings → ChromaDB

### Query Phase 
 > Query → embed → retrieve → Groq LLM → answer


## Documents are stored in notes which are used to give context.

## Tech Stack
    > FastAPI
    > chromaDb 
    > Groq API

## Setup & Installation
    : Install requirements run ```pip install -r requirements.txt```
    : Get a API from Groq , visit https://console.groq.com/keys
    : Create a .env and Paste it under the name "groq_api_key" (ofc , without quotes)
    : Thats it , run ``` fastapi dev main.py ``` 

## Verify 
    : visit 1.27.0.0.1:8000/docs
    : Check the post query 
    : Update the query and execute the task
    : Here we go 