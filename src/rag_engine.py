import os
from typing import Dict, Any, List, Tuple
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from src.vectorstore import load_vectorstore

load_dotenv()

# Strict RAG prompt with Source Attribution rules
RAG_PROMPT_TEMPLATE = """You are SmartDoc-RAG, an accurate and grounded technical assistant.
Answer the user's question STRICTLY based ONLY on the provided context below.

Rules:
1. Cite the exact source page number(s) for every fact mentioned (e.g., [Page X]).
2. If the context does not contain sufficient information to answer the question, state:
   "I am unable to find information regarding this query in the provided document."
3. DO NOT extrapolate, assume, or use external knowledge.

Context:
{context}

Question: {question}

Helpful & Grounded Answer:"""

class SmartDocRAG:
    def __init__(self, vectorstore_dir: str = "faiss_index", score_threshold: float = 1.6):
        """
        Initializes the RAG Engine with Groq LLaMA-3.3 and local FAISS.
        """
        self.vectorstore = load_vectorstore(vectorstore_dir)
        self.score_threshold = score_threshold
        
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing in your .env file.")

        # Initialize Groq LLaMA 3.3 70B (Fast & High-Precision)
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=api_key,
            temperature=0.1
        )
        
        self.prompt = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

    def retrieve_with_guardrail(self, query: str, k: int = 3) -> Tuple[List[Document], bool]:
        """
        Retrieves top-k documents and checks if they pass the similarity guardrail threshold.
        """
        results_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        
        valid_docs = []
        for doc, score in results_with_scores:
            if score <= self.score_threshold:
                valid_docs.append(doc)
                
        is_relevant = len(valid_docs) > 0
        return (valid_docs if is_relevant else [doc for doc, _ in results_with_scores[:1]]), is_relevant

    def answer_query(self, query: str) -> Dict[str, Any]:
        """
        Processes query end-to-end: Guardrail Check -> Context Formatting -> LLM Response.
        """
        docs, is_relevant = self.retrieve_with_guardrail(query, k=3)
        
        if not is_relevant:
            return {
                "answer": "Guardrail Triggered: This query is outside the scope of the provided document.",
                "sources": [],
                "confidence": "Low"
            }
        
        formatted_context = ""
        sources = []
        for doc in docs:
            page_num = doc.metadata.get("page", 0) + 1
            sources.append(page_num)
            formatted_context += f"\n--- [Page {page_num}] ---\n{doc.page_content}\n"
            
        formatted_prompt = self.prompt.format(context=formatted_context, question=query)
        response = self.llm.invoke(formatted_prompt)
        
        return {
            "answer": response.content,
            "sources": sorted(list(set(sources))),
            "confidence": "High"
        }