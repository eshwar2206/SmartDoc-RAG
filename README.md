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
flowchart TD
    A["Raw PDF Document"] --> B["Recursive Character Chunking (500 chars / 50 overlap)"]
    B --> C["Embedding Model (all-MiniLM-L6-v2)"]
    C --> D["In-Memory FAISS Vector Index"]
    E["User Query"] --> F["Top-k Similarity Search"]
    D --> F
    F --> G{"Distance Guardrail Score <= 1.6?"}
    G -- Yes / Relevant --> H["Grounded Prompt + Page Citations"]
    G -- No / Out of Scope --> I["Fallback: Out-of-Domain Refusal"]
    H --> J["Groq LLaMA 3.3 70B Versatile"]
    J --> K["Streamlit UI Response"]
    I --> K
```

---

## 🚀 Key Features

* **Zero-Hallucination Guardrail:** Implements vector distance thresholding (score <= 1.6). Queries outside the semantic distribution of the uploaded document trigger an automatic fallback refusal rather than generating hallucinations.
* **Deterministic Source Attribution:** Retains metadata across all splits, ensuring the model cites exact page numbers (`[Page X]`) for every factual claim.
* **Low Latency Pipeline:** Employs local CPU-based embedding generation (`all-MiniLM-L6-v2`) and Groq's LPUs for sub-second LLM reasoning.
* **Full-Featured Interface:** Built with Streamlit for drag-and-drop document ingestion, instant vectorization, and interactive multi-turn question answering.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development environment |
| **Orchestration** | LangChain | RAG pipeline coordination & prompt templates |
| **Embeddings** | Hugging Face (`all-MiniLM-L6-v2`) | Lightweight 384-dimensional dense representations |
| **Vector DB** | FAISS (CPU) | High-performance local similarity search |
| **LLM Inference** | Groq (`llama-3.3-70b-versatile`) | Fast grounded reasoning and synthesis |
| **Web Interface** | Streamlit | Responsive dashboard & session state management |

---

## 📂 Repository Structure

```text
SmartDoc-RAG/
├── app.py                 # Streamlit web application & UI logic
├── requirements.txt       # Project dependencies
├── .env                   # Local API keys (git-ignored)
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # PDF extraction & semantic text splitting
│   ├── vectorstore.py     # Embedding creation & FAISS index management
│   └── rag_engine.py      # LLM reasoning, prompt guardrails & retrieval
├── test_ingestion.py      # Test script for document loading & chunking
├── test_vectorstore.py    # Test script for embedding search & distance scoring
├── test_rag.py            # Test script for end-to-end RAG verification
└── README.md
```

---

## 💻 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/eshwar2206/SmartDoc-RAG.git](https://github.com/eshwar2206/SmartDoc-RAG.git)
cd SmartDoc-RAG
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Key
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 5. Launch Application
```bash
streamlit run app.py
```

---

## 📊 Evaluation & Guardrail Verification

| Scenario | Input Query Type | Engine Behavior | Output |
| :--- | :--- | :--- | :--- |
| **In-Domain Query** | Fact present in text | Retrieves top chunks (score <= 1.6), synthesizes context | Exact answer with `[Page X]` citations |
| **Out-of-Domain Query** | Completely unrelated question | Distance cutoff fails (score > 1.6) | Refusal: *"Query is outside document scope"* |
| **Ambiguous / Borderline** | Missing detail within topic | Retrieves context, triggers prompt guardrail | *"Unable to find information in document"* |

---

## 📜 License
Distributed under the MIT License.
