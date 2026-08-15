# SmartDoc-RAG: Grounded Document Intelligence

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smartdoc-rag-eshwar.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-orange.svg)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/VectorStore-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/LLM_Inference-Groq_LLaMA_3.3_70B-red.svg)](https://groq.com/)

**SmartDoc-RAG** is an end-to-end Retrieval-Augmented Generation (RAG) system built with LangChain, FAISS, and Groq LLaMA 3.3 70B for fast, grounded, and hallucination-free question answering over complex PDF documents.

🚀 **Live Demo:** [smartdoc-rag-eshwar.streamlit.app](https://smartdoc-rag-eshwar.streamlit.app)

---

## ⚡ Key Highlights & Architecture

```text
[Raw PDF Document]
       │
       ▼
[Recursive Character Chunking (500 tokens / 50 overlap)]
       │
       ▼
[Embedding Generation (sentence-transformers/all-MiniLM-L6-v2)]
       │
       ▼
[In-Memory FAISS Vector Index (L2 / Cosine Similarity)]
       │                                      │
       │                                      ├─────────────────── User Query
       ▼                                      │
[Top-k Similarity Search] ────────────────────┼─────────────────> [Distance Guardrail
Check (<= 1.6)]
       │
       ├──────────────────────────────────────┼──────────────────────────────────────┐
       │                                                                             │
       ▼ (Pass)                                                                      ▼ (Fail)
[Grounded Prompt + Citations]                                         [Fallback: Out-of-Domain Block]
       │
       ▼
[Groq LLaMA 3.3 70B Versatile]
       │
       ▼
[Streamlit UI Response]
Zero-Hallucination Guardrail: Implements vector distance thresholding ($\le 1.6$) to block out-of-domain queries.Deterministic Source Attribution: Retains metadata across all splits, ensuring exact page citations.Low Latency Pipeline: Employs local CPU-based embedding generation (all-MiniLM-L6-v2) and Groq LLaMA 3.3 70B for ultra-fast inference.Full-Featured Interface: Built with Streamlit for drag-and-drop document ingestion, chat history, and metric inspection.🛠️ Tech StackComponentTechnologyDescriptionLanguagePython 3.10+Core development environmentOrchestrationLangChainRAG pipeline coordination & prompt templatesEmbeddingsHugging Face (all-MiniLM-L6-v2)Lightweight, 384-dimensional dense representationsVector DBFAISS (CPU)High-performance local similarity searchLLM InferenceGroq (llama-3.3-70b-versatile)Ultra-fast context synthesisWeb InterfaceStreamlitResponsive dashboard & session state management📂 Repository StructurePlaintextSmartDoc-RAG/
├── app.py                 # Streamlit web application & UI logic
├── requirements.txt       # Project dependencies
├── .env.example           # Environment variables template
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # PDF extraction & semantic text splitting
│   ├── vectorstore.py     # Embedding creation & FAISS index management
│   └── rag_engine.py      # LLM reasoning, prompt guardrails & retrieval
└── tests/
    ├── test_ingestion.py   # Unit test for document loading & chunking
    ├── test_vectorstore.py # Unit test for embedding search & distance scoring
    └── test_rag.py         # Integration test for end-to-end RAG verification
└── README.md
🚀 Local Installation & Setup1. Clone the RepositoryBashgit clone [https://github.com/eshwar2206/SmartDoc-RAG.git](https://github.com/eshwar2206/SmartDoc-RAG.git)
cd SmartDoc-RAG
2. Create and Activate Virtual EnvironmentBash# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
3. Install DependenciesBashpip install -r requirements.txt
4. Configure Environment VariablesCreate a .env file in the root directory:BashGROQ_API_KEY=gsk_your_groq_api_key_here
5. Launch ApplicationBashstreamlit run app.py
Open your browser at http://localhost:8501.📊 Evaluation & Guardrail VerificationScenarioInput Query TypeEngine BehaviorOutputIn-Domain QueryFact present in textRetrieves top chunks ($\le 1.6$), synthesizes contextExact answer with [Page X] citationsOut-of-Domain QueryCompletely unrelated questionDistance cutoff fails ($> 1.6$)Graceful refusal: "Query is outside document scope"Ambiguous / Edge CaseMissing detail within topicRetrieves context, triggers prompt guardrail"I am unable to find information regarding this query..."
