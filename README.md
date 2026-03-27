# RAG-Based Banking Document Assistant using LLMs

This project implements an AI-powered Retrieval-Augmented Generation (RAG) system for intelligent question-answering over banking documents such as KYC and AML policies. It leverages Large Language Models (LLMs), vector embeddings, and semantic search to retrieve relevant context and generate accurate, source-grounded responses.

---

## Overview

Banking documents such as KYC policies, AML regulations, and compliance manuals are typically large and difficult to navigate. This system allows users to ask questions in natural language and retrieves accurate, context-based answers directly from multiple documents.

All responses are grounded in the source documents, with references provided for transparency and reliability.

---

## Features

* Multi-document PDF processing (KYC, AML, and policy documents)
* Semantic search using FAISS vector database
* Context-aware answer generation using LLMs
* Source attribution with document name and page reference
* Interactive interface built with Streamlit
* Efficient document chunking and retrieval pipeline

---

## Architecture

User Query
→ Query Embedding
→ FAISS Vector Search
→ Relevant Document Retrieval
→ Context Injection (Prompt Engineering)
→ LLM (OpenAI)
→ Answer with Source Reference

---

## Technology Stack

* Python
* LangChain (LCEL)
* OpenAI API(LLMs)
* FAISS (Vector Database)
* Embeddings
* Semantic Search
* Streamlit
* PyPDF
* Prompt Engineering
---

## Project Structure

```
rag-knowledge-assistant/
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── README.md
└── data/
    ├── KYC_MASTER_PDF_BANK_TEST.pdf
    ├── KYC2.pdf
    ├── moneylaunderingact2002PMLA.pdf
```

---

## Setup Instructions

1. Clone the repository

```
git clone https://github.com/your-username/rag-banking-assistant.git
cd rag-banking-assistant
```

2. Create a virtual environment

```
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies

```
pip install -r requirements.txt
```

4. Set OpenAI API Key

```
set OPENAI_API_KEY=your_api_key_here
```

5. Run the application

```
streamlit run app.py
```

---

## Key Highlights

* Built a multi-document RAG pipeline using LangChain
* Implemented FAISS for efficient similarity-based retrieval
* Designed an explainable AI system with source attribution
* Applied domain-specific knowledge (banking documents)

---

## Future Improvements

* Add conversational memory
* Enable document upload through UI
* Deploy using cloud platforms (AWS / Streamlit Cloud)
* Improve retrieval accuracy with reranking

---
