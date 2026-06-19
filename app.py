import os
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚"
)

st.title("📚 Multi PDF RAG Chatbot")

# -----------------------
# Models
# -----------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# -----------------------
# Upload PDFs
# -----------------------

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

# -----------------------
# Build Vector DB
# -----------------------

if uploaded_files:

    all_docs = []

    for uploaded_file in uploaded_files:

        temp_path = os.path.join(
            "temp",
            uploaded_file.name
        )

        os.makedirs("temp", exist_ok=True)

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        loader = PyPDFLoader(temp_path)

        docs = loader.load()

        for doc in docs:
            doc.metadata["pdf_name"] = uploaded_file.name

        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(all_docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    question = st.text_input(
        "Ask a question"
    )
    
    if st.button("Ask") and question:

        docs = retriever.invoke(question)

        context_parts = []

        for doc in docs:

            source = doc.metadata.get(
                "pdf_name",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                "Unknown"
            )

            context_parts.append(
                f"""
SOURCE: {source}
PAGE: {page}

CONTENT:
{doc.page_content}
"""
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a helpful assistant.

Use ONLY the provided context.

If answer is unavailable,
say you could not find it.

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)

        st.subheader("Sources")

        seen = set()

        for doc in docs:

            source = doc.metadata.get(
                "pdf_name",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                "Unknown"
            )

            key = (source, page)

            if key not in seen:

                seen.add(key)

                st.write(
                    f"📄 {source} | Page {page}"
                )