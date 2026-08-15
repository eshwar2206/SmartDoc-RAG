import os
from typing import List
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Using a lightweight, high-performance local embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initializes and returns a local HuggingFace embedding model.
    Runs entirely on CPU without requiring an external API key.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}  # Normalizes vectors for cosine similarity
    )

def create_and_save_vectorstore(
    chunks: List[Document], 
    save_dir: str = "faiss_index"
) -> FAISS:
    """
    Generates embeddings for document chunks and saves the FAISS index to disk.
    """
    embeddings = get_embedding_model()
    print("[*] Generating embeddings and building FAISS index...")
    
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectorstore.save_local(save_dir)
    
    print(f"[✓] FAISS vector index saved locally at '{save_dir}'.")
    return vectorstore

def load_vectorstore(save_dir: str = "faiss_index") -> FAISS:
    """
    Loads an existing FAISS index from disk.
    """
    if not os.path.exists(save_dir):
        raise FileNotFoundError(f"FAISS index not found at '{save_dir}'. Build it first.")
        
    embeddings = get_embedding_model()
    vectorstore = FAISS.load_local(
        save_dir, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    print(f"[✓] Successfully loaded FAISS index from '{save_dir}'.")
    return vectorstore