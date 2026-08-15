from src.rag_engine import SmartDocRAG

def main():
    print("[*] Initializing SmartDoc-RAG Engine...")
    rag = SmartDocRAG()
    
    # Test 1: In-domain question (should answer with page citations)
    query_1 = "What is the primary topic or method proposed in the document?"
    print(f"\n[Test 1] Query: '{query_1}'")
    res_1 = rag.answer_query(query_1)
    print(f"Confidence: {res_1['confidence']}")
    print(f"Sources: Pages {res_1['sources']}")
    print(f"Answer:\n{res_1['answer']}\n" + "="*50)
    
    # Test 2: Out-of-domain question (should trigger guardrail / refusal)
    query_2 = "What is the recipe for making Italian pasta?"
    print(f"\n[Test 2] Query: '{query_2}'")
    res_2 = rag.answer_query(query_2)
    print(f"Confidence: {res_2['confidence']}")
    print(f"Answer:\n{res_2['answer']}")

if __name__ == "__main__":
    main()