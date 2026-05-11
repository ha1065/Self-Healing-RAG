import os 
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from dotenv import load_dotenv

load_dotenv()

chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(name="knowledge_base",metadata={"hnsw:space": "cosine"})

def load_and_process_documents(docs_folder: str):

    all_chunks = []

    textsplitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50, length_function=len)
    doc_path = Path(docs_folder)
    for txt_file in doc_path.glob("*.txt"):
        loader = TextLoader(txt_file)
        documents = loader.load()
        chunks = textsplitter.split_documents(documents)
        all_chunks.extend(chunks)
        print(f" Loaded and split {txt_file} into {len(chunks)} chunks.")
    return all_chunks

def ingest_chunks_to_chroma(chunks):
   documents = [chunk.page_content for chunk in chunks]
   ids = [f"chunk_{i}" for i in range(len(chunks))]
   metadata = [{"source": chunk.metadata.get("source", "unknown")} for chunk in chunks]

   collection.add(ids=ids, documents=documents, metadatas=metadata)
   print(f"Stored {len(documents)} chunks in ChromaDB.")


if __name__ == "__main__":
    print("Starting document ingestion...")
    chunks = load_and_process_documents("docs")
    if not chunks:
        print("No documents found to process.")
    else:
        ingest_chunks_to_chroma(chunks)
        print(f"\nDone! Total chunks processed and stored: {len(chunks)}")
        print("Document ingestion completed. Your Knowledge Base is ready for querying!")


   