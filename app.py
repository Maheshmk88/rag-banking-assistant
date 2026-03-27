import os
import tempfile
import streamlit as st
from rag_pipeline import load_pdfs, split_documents, create_vector_store, create_qa_chain, ask

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Banking Document Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM STYLING
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #0d2137 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #a8c8e8; margin: 0.3rem 0 0; font-size: 0.95rem; }

    .status-box {
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }
    .status-ready    { background: #d4edda; border-left: 4px solid #28a745; color: #155724; }
    .status-waiting  { background: #fff3cd; border-left: 4px solid #ffc107; color: #856404; }

    .doc-badge {
        display: inline-block;
        background: #e8f0fe;
        color: #1a3a5c;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.82rem;
        margin: 0.2rem;
        border: 1px solid #c5d8f5;
    }
    .source-tag {
        background: #f0f4ff;
        border: 1px solid #c5d8f5;
        border-radius: 6px;
        padding: 0.4rem 0.8rem;
        font-size: 0.82rem;
        color: #1a3a5c;
        margin-top: 0.5rem;
        font-family: monospace;
    }
    .disclaimer {
        background: #fff8e1;
        border-left: 4px solid #ff9800;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #5d4037;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Banking Document Assistant</h1>
    <p>AI-powered knowledge retrieval from banking documents · Answers grounded strictly in uploaded content</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Document upload and controls
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Document Upload")
    st.caption("Upload banking PDFs — KYC guidelines, loan policies, compliance docs, FAQs")

    uploaded_files = st.file_uploader(
        "Select PDF files (up to 4)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Supported: RBI guidelines, KYC/AML docs, bank policy PDFs, FAQ documents"
    )

    if uploaded_files:
        st.markdown("**Uploaded files:**")
        for f in uploaded_files:
            size_kb = round(len(f.getvalue()) / 1024, 1)
            st.markdown(f'<span class="doc-badge">{f.name} ({size_kb} KB)</span>',
                        unsafe_allow_html=True)

    st.divider()

    build_btn = st.button(
        "Build Knowledge Base",
        use_container_width=True,
        type="primary",
        disabled=not uploaded_files
    )

    if st.session_state.get("chain"):
        if st.button("Clear and Reset", use_container_width=True):
            for key in ["chain", "chat_history", "pdf_names", "doc_count", "chunk_count"]:
                st.session_state.pop(key, None)
            st.rerun()

    st.divider()
    st.markdown("### How it works")
    st.caption("""
1. Upload your banking PDFs
2. Click Build Knowledge Base
3. Ask questions in natural language
4. Every answer cites its source document and page number
5. Questions outside the documents get a clear refusal — no guessing
    """)

    st.divider()
    st.caption("Built with LangChain · OpenAI GPT-4o · ChromaDB · PyMuPDF")

# ─────────────────────────────────────────────────────────────────────────────
# BUILD KNOWLEDGE BASE
# ─────────────────────────────────────────────────────────────────────────────
if build_btn and uploaded_files:
    with st.spinner("Processing PDFs and building vector store..."):
        tmp_dir = tempfile.mkdtemp()
        tmp_paths = []
        for uf in uploaded_files:
            tmp_path = os.path.join(tmp_dir, uf.name)
            with open(tmp_path, "wb") as f:
                f.write(uf.getvalue())
            tmp_paths.append(tmp_path)

        docs   = load_pdfs(tmp_paths)
        chunks = split_documents(docs)
        db     = create_vector_store(chunks)
        chain  = create_qa_chain(db)

        st.session_state["chain"]       = chain
        st.session_state["chat_history"] = []
        st.session_state["pdf_names"]   = [uf.name for uf in uploaded_files]
        st.session_state["doc_count"]   = len(docs)
        st.session_state["chunk_count"] = len(chunks)

    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHAT AREA
# ─────────────────────────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    # Welcome screen
    st.markdown("""
    <div class="status-box status-waiting">
        Upload your banking PDFs in the sidebar and click <strong>Build Knowledge Base</strong> to get started.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Suggested document types")
        st.markdown("""
- RBI KYC Master Directions
- KYC / AML policy documents
- PMLA compliance circulars
        """)
    with col2:
        st.markdown("#### Example questions you can ask")
        st.markdown("""
- *What are the KYC requirements for a new savings account?*
- *What documents are required for a home loan application?*
- *What are the penalties for non-compliance with AML guidelines?*

        """)

    st.markdown("""
    <div class="disclaimer">
        Note: This tool answers strictly from the uploaded documents only. It will not guess,
        infer, or use outside knowledge. All answers include a source citation with page number.
    </div>
    """, unsafe_allow_html=True)

else:
    # Knowledge base ready — show status
    pdf_names   = st.session_state.get("pdf_names", [])
    doc_count   = st.session_state.get("doc_count", 0)
    chunk_count = st.session_state.get("chunk_count", 0)

    st.markdown(f"""
    <div class="status-box status-ready">
        Knowledge base ready &nbsp;·&nbsp; <strong>{len(pdf_names)} document(s)</strong> &nbsp;·&nbsp;
        {doc_count} pages &nbsp;·&nbsp; {chunk_count} indexed chunks
    </div>
    """, unsafe_allow_html=True)

    docs_html = " ".join(
        f'<span class="doc-badge">{name}</span>' for name in pdf_names
    )
    st.markdown(docs_html, unsafe_allow_html=True)
    st.markdown("")

    # ── Chat history display ──────────────────────────────────────────────────
    for entry in st.session_state.get("chat_history", []):
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])

    # ── Chat input ────────────────────────────────────────────────────────────
    question = st.chat_input("Ask a question about your banking documents...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                answer = ask(st.session_state["chain"], question)
            st.write(answer)

        st.session_state["chat_history"].append({
            "question": question,
            "answer":   answer
        })

    # ── Export chat history ───────────────────────────────────────────────────
    if st.session_state.get("chat_history"):
        st.divider()
        history = st.session_state["chat_history"]
        export_text = "\n\n".join(
            f"Q: {e['question']}\nA: {e['answer']}"
            for e in history
        )
        st.download_button(
            label="Export chat history",
            data=export_text,
            file_name="banking_assistant_chat.txt",
            mime="text/plain",
            use_container_width=False
        )