import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_document(file_path: str) -> List[Document]:
    """
    Loads a PDF file and extracts text page by page with metadata.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found at: {file_path}")
    
    loader = PyPDFLoader(file_path)
    raw_pages = loader.load()
    print(f"[✓] Successfully loaded '{file_path}' ({len(raw_pages)} pages).")
    return raw_pages

def chunk_documents(
    documents: List[Document], 
    chunk_size: int = 500, 
    chunk_overlap: int = 50
) -> List[Document]:
    """
    Splits documents into overlapping chunks using semantic separators.
    Preserves document metadata (e.g., page numbers) for source attribution.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"[✓] Generated {len(chunks)} chunks with size={chunk_size} and overlap={chunk_overlap}.")
    return chunks