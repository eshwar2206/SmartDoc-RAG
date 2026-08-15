import os
from src.ingestion import load_document, chunk_documents
from src.vectorstore import create_and_save_vectorstore, load_vectorstore

def main():
    pdf_path = os.path.join("data", "sample.pdf")
    index_dir = "faiss_index"
    
    # 1. Ingest and chunk
    raw_docs = load_document(pdf_path)
    chunks = chunk_documents(raw_docs, chunk_size=500, chunk_overlap=50)
    
    # 2. Build and save FAISS index
    create_and_save_vectorstore(chunks, save_dir=index_dir)
    
    # 3. Load the index from disk
    vectorstore = load_vectorstore(save_dir=index_dir)
    
    # 4. Perform a semantic similarity test query
    query = "What is the main topic or architecture discussed in the paper?"
    print(f"\n[*] Running test query: '{query}'")
    
    # Retrieve top 2 most relevant chunks with similarity score
    results = vectorstore.similarity_search_with_score(query, k=2)
    
    print("\n--- RETRIEVAL RESULTS ---")
    for rank, (doc, score) in enumerate(results, start=1):
        print(f"\n[Match {rank}] (Distance Score: {score:.4f} | Page: {doc.metadata.get('page', 0) + 1})")
        print(f"Content:\n{doc.page_content.strip()[:250]}...\n" + "-"*35)

if __name__ == "__main__":
    main()