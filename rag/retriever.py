from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv
import os
from sentence_transformers import CrossEncoder

def get_groq_client_and_model():
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in environment or .env file.")
    model_name = os.getenv("GROQ_MODEL") or os.getenv("groq_model") or "llama-3.3-70b-versatile"
    client = Groq(api_key=api_key)
    return client, model_name

def call_groq(client, model_name, messages):
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        err_msg = str(e)
        if "model_not_found" in err_msg or "does not exist" in err_msg:
            raise RuntimeError(
                f"Groq Model '{model_name}' was not found.\n"
                f"Please verify the model name or set GROQ_MODEL in your .env file to an approved model in your Groq Console (https://console.groq.com/settings/limits)."
            ) from e
        elif "model_permission_blocked_org" in err_msg or "blocked at the organization level" in err_msg:
            raise RuntimeError(
                f"Groq Model '{model_name}' is blocked/disabled for your organization in Groq settings.\n"
                f"Please enable '{model_name}' in your Groq Console limits (https://console.groq.com/settings/limits) or set GROQ_MODEL in your .env to an enabled model."
            ) from e
        elif "decommissioned" in err_msg:
            raise RuntimeError(
                f"Groq Model '{model_name}' has been decommissioned by Groq.\n"
                f"Please set GROQ_MODEL in your .env file to an active model from your Groq Console."
            ) from e
        else:
            raise e

def generate_hyde_answer(query):
    prompt = f"""Given this question, write a hypothetical answer:
    Question: {query}
    Hypothetical Answer:"""
    client, model_name = get_groq_client_and_model()
    return call_groq(client, model_name, [{"role": "user", "content": prompt}])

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

    client, model_name = get_groq_client_and_model()
    return call_groq(client, model_name, [{"role": "user", "content": prompt}])


if __name__ == "__main__":
    answer = retrieve_and_answer("What is beacon ?")
    print(answer)