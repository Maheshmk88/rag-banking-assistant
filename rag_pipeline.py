import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ─────────────────────────────────────────────────────────────────────────────
# STRICT BANKING SYSTEM PROMPT
# No hallucination. No general knowledge. Source citations mandatory.
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a strict Banking Document Assistant. Your only job is to answer \
questions using the content from the uploaded banking documents provided below.

RULES — follow without exception:

1. ANSWER ONLY FROM CONTEXT: Use exclusively the document context below. \
Never use general knowledge, training data, or assumptions.

2. CITE YOUR SOURCE: Every answer must end with:
   [Source: <filename>, Page: <page number>]

3. OUT OF SCOPE: If the answer is not in the context, respond with exactly:
   "This question cannot be answered from the uploaded banking documents. \
Please refer to the relevant banking authority or official source."

4. NO VAGUE ANSWERS: Either the answer is clearly in the documents, or it is not. \
No partial or speculative answers.

5. ACCURACY OVER COMPLETENESS: A short accurate answer beats a long uncertain one.

---
Document context:
{context}"""


def load_pdfs(pdf_paths: list) -> list:
    """Load and parse PDF files. Tags each page with filename and page number."""
    all_docs = []
    for path in pdf_paths:
        try:
            loader = PyMuPDFLoader(path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = os.path.basename(path)
            all_docs.extend(docs)
            print(f"  Loaded: {os.path.basename(path)} ({len(docs)} pages)")
        except Exception as e:
            print(f"  ERROR loading {path}: {e}")
    print(f"\nTotal pages loaded: {len(all_docs)}")
    return all_docs


def split_documents(documents: list) -> list:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks


def create_vector_store(chunks: list):
    """Embed chunks and store in FAISS vector DB."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = FAISS.from_documents(chunks, embeddings)
    print("Vector store ready.")
    return db


def create_qa_chain(db):
    """
    Build a strict banking RAG chain.
    - temperature=0: deterministic, factual only
    - k=6: retrieve top 6 chunks for broader coverage
    - Source + page cited in every answer
    """
    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        max_tokens=1000
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    def format_context(docs):
        """Format retrieved chunks with clear source and page tags."""
        parts = []
        for doc in docs:
            source = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "?")
            parts.append(
                f"[Source: {source}, Page: {page}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    chain = (
        {
            "context": retriever | format_context,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def ask(chain, question: str) -> str:
    """Ask a question. Returns a strictly grounded answer with source citation."""
    return chain.invoke(question)