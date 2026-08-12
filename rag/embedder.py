
from sentence_transformers import SentenceTransformer
import chromadb
from rag.loader import load_document

def embed_and_store():
    chunks = load_document()

    client = chromadb.PersistentClient(path="chroma_db")

    client.delete_collection("rag_notes")
    collection = client.get_or_create_collection("rag_notes")

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    for i , chunk in enumerate(chunks):
        embeddings = model.encode(chunk)
        collection.add(
            documents=[chunk],
            embeddings =[embeddings.tolist()],
            ids = [f"chunk_{i}"]
        )


if __name__ == "__main__":
    embed_and_store()