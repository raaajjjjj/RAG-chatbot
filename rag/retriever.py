from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv
import os
from sentence_transformers import CrossEncoder

def generate_hyde_answer(query):
    prompt = f"""Given this question, write a hypothetical answer:
    Question: {query}
    Hypothetical Answer:"""
    load_dotenv()
    client = Groq(api_key=os.getenv("groq_api_key"))
    response = client.chat.completions.create(
        model = "llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def retrieve_and_answer(query: str) -> str:
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    q = model.encode(query)

    cd = chromadb.PersistentClient(path="chroma_db")
    collection = cd.get_or_create_collection("rag_notes")

    results = collection.query(
        query_embeddings = [q.tolist()],
        n_results=3
    )

    chunks = results['documents'][0]
    context = "\n\n".join(chunks)

    query_answer = generate_hyde_answer(query)
    hyde_embedding = model.encode(query_answer)

    results = collection.query(
        query_embeddings = [hyde_embedding.tolist()],
        n_results=10
    )

    chunks = results['documents'][0]
    context = "\n\n".join(chunks)

    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    pairs = [(query, chunk) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores , chunks) , reverse= True)
    top_chunks = [chunk for _ , chunk in ranked[:3]]
    context = "\n\n".join(top_chunks)

    prompt = f"""Answer using ONLY the provided context below.
    If the answer isn't in the Context, say 'I don't know.'
    
    Context:
    {context}

    Question:
    {query}

    Answer:"""

    load_dotenv()
    client = Groq(api_key=os.getenv("groq_api_key"))
    response = client.chat.completions.create(
        model = "llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    answer = retrieve_and_answer("What is beacon ?")
    print(answer)
