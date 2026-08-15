import os
import shutil
import streamlit as st
from src.ingestion import load_document, chunk_documents
from src.vectorstore import create_and_save_vectorstore
from src.rag_engine import SmartDocRAG

# Page Configuration
st.set_page_config(
    page_title="SmartDoc-RAG Engine",
    page_icon="📄",
    layout="wide"
)

# Custom Styling for polished look
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stChatMessage { border-radius: 10px; padding: 10px; }
    .badge-high { color: #00FF66; font-weight: bold; }
    .badge-low { color: #FF4B4B; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.title("📄 SmartDoc-RAG: Grounded Document Intelligence")
st.caption("Retrieval-Augmented Generation with Hallucination Guardrails & Source Attribution")

# Sidebar for PDF Upload & Indexing
with st.sidebar:
    st.header("📂 Document Management")
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
    
    if uploaded_file is not None:
        # Create temp dir to store uploaded file
        os.makedirs("temp_data", exist_ok=True)
        temp_pdf_path = os.path.join("temp_data", uploaded_file.name)
        
        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        if st.button("🚀 Process & Index Document", use_container_width=True):
            with st.spinner("Parsing pages, generating embeddings, and building vector index..."):
                # 1. Ingest
                raw_docs = load_document(temp_pdf_path)
                # 2. Chunk
                chunks = chunk_documents(raw_docs, chunk_size=500, chunk_overlap=50)
                # 3. Vectorstore
                create_and_save_vectorstore(chunks, save_dir="faiss_index")
                
                # Reset RAG engine in session state
                st.session_state.rag_engine = SmartDocRAG()
                st.session_state.doc_processed = True
                st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks from {len(raw_docs)} pages!")

    st.markdown("---")
    st.markdown("### ⚙️ Engine Parameters")
    st.markdown("- **Embedding Model:** `all-MiniLM-L6-v2` (Local)")
    st.markdown("- **LLM Reasoning:** `LLaMA 3.3 70B Versatile`")
    st.markdown("- **Vector Store:** `FAISS (Cosine Distance)`")
    st.markdown("- **Guardrail Cutoff:** `Score <= 1.6`")

# Initialize Chat State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_engine" not in st.session_state:
    if os.path.exists("faiss_index"):
        try:
            st.session_state.rag_engine = SmartDocRAG()
            st.session_state.doc_processed = True
        except Exception:
            st.session_state.rag_engine = None
            st.session_state.doc_processed = False
    else:
        st.session_state.rag_engine = None
        st.session_state.doc_processed = False

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            st.caption(f"📍 **Cited Sources:** Page(s) {', '.join(map(str, message['sources']))}")

# User Input
if prompt := st.chat_input("Ask a question about the document..."):
    if not st.session_state.rag_engine:
        st.warning("Please upload and index a PDF document from the sidebar first.")
    else:
        # Display user message
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Process Query with RAG Engine
        with st.chat_message("assistant"):
            with st.spinner("Searching document & verifying evidence..."):
                response = st.session_state.rag_engine.answer_query(prompt)
                
                # Render answer
                st.markdown(response["answer"])
                
                # Render sources & badge
                if response["sources"]:
                    st.caption(f"📍 **Cited Sources:** Page(s) {', '.join(map(str, response['sources']))}")
                
                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": response.get("sources", [])
                })