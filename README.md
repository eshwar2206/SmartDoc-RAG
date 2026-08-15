Here is the complete, professional README.md for your GitHub repository. Create a file named README.md in your project root, paste the content below, and commit it to GitHub.Markdown# 📄 SmartDoc-RAG: Grounded Document Intelligence

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smartdoc-rag-eshwar.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-orange.svg)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/VectorStore-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/LLM_Inference-Groq_LLaMA_3.3_70B-red.svg)](https://groq.com/)

**SmartDoc-RAG** is an end-to-end Retrieval-Augmented Generation (RAG) system built to query unstructured technical documents with zero hallucinations. It features dynamic semantic chunking, local vector embeddings, in-memory FAISS indexing, algorithmic distance thresholding for guardrails, and deterministic source attribution.

🔗 **Live Demo:** [smartdoc-rag-eshwar.streamlit.app](https://smartdoc-rag-eshwar.streamlit.app/)

---

## ⚡ Key Highlights & Architecture

[Raw PDF Document]│▼[Recursive Character Chunking (500 tokens / 50 overlap)]│▼[Embedding Generation (sentence-transformers/all-MiniLM-L6-v2)]│▼[In-Memory FAISS Vector Index (L2 / Cosine Similarity)]│├───────────────────────── User Query ─────────────────────────┐▼                                                              ▼[Top-k Similarity Search] ──────────────────────────► [Distance Guardrail Check (<= 1.6)]│┌─────────────────────┴─────────────────────┐▼ (Pass)                                    ▼ (Fail)[Grounded Prompt + Citations]               [Fallback: Out-of-Domain Block]│▼[Groq LLaMA 3.3 70B Versatile]│▼[Streamlit UI Response]
* **Zero-Hallucination Guardrail:** Implements vector distance thresholding ($\le 1.6$). Queries outside the semantic distribution of the uploaded document trigger an automatic fallback refusal rather than generating hallucinations.
* **Deterministic Source Attribution:** Retains metadata across all splits, ensuring the model cites exact page numbers (`[Page X]`) for every factual claim.
* **Low Latency Pipeline:** Employs local CPU-based embedding generation (`all-MiniLM-L6-v2`) and Groq's LPUs for sub-second LLM reasoning.
* **Full-Featured Interface:** Built with Streamlit for drag-and-drop document ingestion, instant vectorization, and interactive multi-turn question answering.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development environment |
| **Orchestration** | LangChain | RAG pipeline coordination & prompt templates |
| **Embeddings** | Hugging Face (`all-MiniLM-L6-v2`) | Lightweight, 384-dimensional dense representations |
| **Vector DB** | FAISS (CPU) | High-performance local similarity search |
| **LLM Inference** | Groq (`llama-3.3-70b-versatile`) | Ultra-fast context synthesis & grounded reasoning |
| **Web Interface** | Streamlit | Responsive dashboard & session state management |

---

## 📂 Repository Structure

```text
SmartDoc-RAG/
├── app.py                 # Streamlit web application & UI logic
├── requirements.txt       # Project dependencies
├── .env.example           # Environment variables template
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # PDF extraction & semantic text splitting
│   ├── vectorstore.py     # Embedding creation & FAISS index management
│   └── rag_engine.py      # LLM reasoning, prompt guardrails & retrieval
├── tests/
│   ├── test_ingestion.py  # Unit test for document loading & chunking
│   ├── test_vectorstore.py# Unit test for embedding search & distance scoring
│   └── test_rag.py        # Integration test for end-to-end RAG verification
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
4. Configure Environment VariablesCreate a .env file in the root directory:Code snippetGROQ_API_KEY=gsk_your_groq_api_key_here
5. Launch ApplicationBashstreamlit run app.py
Open your browser at http://localhost:8501.📊 Evaluation & Guardrail VerificationScenarioInput Query TypeEngine BehaviorOutputIn-Domain QueryFact present in textRetrieves top chunks ($\le 1.6$), synthesizes contextExact answer with [Page X] citationsOut-of-Domain QueryCompletely unrelated questionDistance cutoff fails ($> 1.6$)Graceful refusal: "Query is outside document scope"Ambiguous / BorderlineMissing detail within topicRetrieves context, triggers prompt guardrail"I am unable to find information regarding this query..."📜 LicenseDistributed under the MIT License. See LICENSE for more information.
---

### Step to Push the README to GitHub

Run the following in your terminal:

```bash
git add README.md
git commit -m "docs: add comprehensive README with architecture and live demo badge"
git push origin main
