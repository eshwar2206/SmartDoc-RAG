# 📄 SmartDoc-RAG: Grounded Document Intelligence

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smartdoc-rag-eshwar.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-orange.svg)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/VectorStore-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/LLM_Inference-Groq_LLaMA_3.3_70B-red.svg)](https://groq.com/)

**SmartDoc-RAG** is an end-to-end Retrieval-Augmented Generation (RAG) system built to query unstructured technical documents with zero hallucinations. It features dynamic semantic chunking, local vector embeddings, in-memory FAISS indexing, algorithmic distance thresholding for guardrails, and deterministic source attribution.

🔗 **Live Demo:** [smartdoc-rag-eshwar.streamlit.app](https://smartdoc-rag-eshwar.streamlit.app/)

---

## ⚡ Architecture Flow

```mermaid
graph TD
    A[Raw PDF Document] --> B[Recursive Character Chunking<br/>500 chars / 50 overlap]
    B --> C[Embedding Model<br/>all-MiniLM-L6-v2]
    C --> D[(In-Memory FAISS Vector Index)]
    E[User Query] --> F[Top-k Similarity Search]
    D --> F
    F --> G{Distance Guardrail<br/>Score &le; 1.6?}
    G -- Yes / Relevant --> H[Grounded Prompt + Page Citations]
    G -- No / Out of Scope --> I[Fallback: Out-of-Domain Refusal]
    H --> J[Groq LLaMA 3.3 70B Versatile]
    J --> K[Streamlit UI Chat Response]
    I --> K
🚀 Key FeaturesZero-Hallucination Guardrail: Implements vector distance thresholding ($\le 1.6$). Queries outside the semantic scope of the uploaded document trigger an automatic fallback refusal rather than generating hallucinations.Deterministic Source Attribution: Retains metadata across all splits, ensuring the model cites exact page numbers ([Page X]) for every factual claim.Low Latency Pipeline: Employs local CPU-based embedding generation (all-MiniLM-L6-v2) and Groq LPUs for sub-second inference.Full-Featured Interface: Built with Streamlit for drag-and-drop document ingestion, instant vectorization, and interactive multi-turn question answering.🛠️ Tech StackComponentTechnologyPurposeLanguagePython 3.10+Core pipeline developmentOrchestrationLangChainRAG pipeline coordination & prompt templatesEmbeddingsHugging Face (all-MiniLM-L6-v2)Lightweight 384-dimensional local dense representationsVector DatabaseFAISS (CPU)In-memory similarity searchLLM InferenceGroq (llama-3.3-70b-versatile)Fast grounded reasoning and synthesisUser InterfaceStreamlitWeb application and session state management📂 Repository StructurePlaintextSmartDoc-RAG/
├── app.py                 # Streamlit web application & UI logic
├── requirements.txt       # Project dependencies
├── .env                   # Local API keys (ignored by git)
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # PDF extraction & semantic text splitting
│   ├── vectorstore.py     # Embedding creation & FAISS index management
│   └── rag_engine.py      # LLM reasoning, prompt guardrails & retrieval
├── test_ingestion.py      # Test script for document loading & chunking
├── test_vectorstore.py    # Test script for embedding search & distance scoring
├── test_rag.py            # Test script for end-to-end RAG verification
└── README.md
💻 Local Setup & Installation1. Clone the RepositoryBashgit clone [https://github.com/eshwar2206/SmartDoc-RAG.git](https://github.com/eshwar2206/SmartDoc-RAG.git)
cd SmartDoc-RAG
2. Create and Activate Virtual EnvironmentBash# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
3. Install DependenciesBashpip install -r requirements.txt
4. Configure API KeyCreate a .env file in the root directory:Code snippetGROQ_API_KEY=gsk_your_groq_api_key_here
5. Run the ApplicationBashstreamlit run app.py
📊 Guardrail Verification & EvaluationScenarioInput Query TypeEngine BehaviorOutputIn-Domain QueryFact present in textRetrieves top chunks ($\le 1.6$), synthesizes contextExact answer with [Page X] citationsOut-of-Domain QueryCompletely unrelated questionDistance cutoff fails ($> 1.6$)Refusal: "Query is outside document scope"Missing DetailUnstated detail within topicRetrieves context, triggers prompt guardrail"Unable to find information in document"📜 LicenseDistributed under the MIT License.
---

### How to update it on GitHub

Run these commands in your VS Code terminal:

```bash
git add README.md
git commit -m "fix: format README with native Mermaid diagram and tables"
git push origin main
