import os
from src.ingestion import load_document, chunk_documents

def main():
    pdf_path = os.path.join("data", "sample.pdf")
    
    # 1. Load document
    raw_docs = load_document(pdf_path)
    
    # 2. Chunk document
    chunks = chunk_documents(raw_docs, chunk_size=500, chunk_overlap=50)
    
    # 3. Inspect sample chunks
    print("\n--- SAMPLE CHUNK INSPECTION ---")
    for idx, chunk in enumerate(chunks[:2]):
        print(f"\n[Chunk {idx + 1}] (Source Page: {chunk.metadata.get('page', 0) + 1})")
        print(f"Content Length: {len(chunk.page_content)} characters")
        print(f"Preview:\n{chunk.page_content.strip()[:200]}...\n" + "-"*35)

if __name__ == "__main__":
    main()