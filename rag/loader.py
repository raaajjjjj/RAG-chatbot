import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_document():
    all_text = ""
    p = "notes"
    for e in os.scandir(p):
        if e.name.endswith(".txt"):
            with open(e.path , "r") as f:
                content = f.read()
                all_text += content
        elif e.name.endswith(".pdf"):
            loader = PyPDFLoader(e.path)
            pages = loader.load()

            for page in pages:
                all_text += page.page_content


    splitter = RecursiveCharacterTextSplitter(chunk_size = 500 , chunk_overlap = 50)
    chunks = splitter.split_text(all_text)
    print(f"Total chunks: {len(chunks)}")
    return chunks


if __name__ == "__main__":
    load_document()