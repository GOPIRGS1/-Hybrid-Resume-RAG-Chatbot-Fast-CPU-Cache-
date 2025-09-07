import streamlit as st
from tempfile import NamedTemporaryFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import numpy as np
import re

# -----------------------------
# Cached Helper Functions
# -----------------------------
@st.cache_data(show_spinner=False)
def load_pdf_to_docs(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load_and_split()
    return docs

@st.cache_resource(show_spinner=False)
def embed_documents(docs):
    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embeddings_model.embed_documents([doc.page_content for doc in docs])
    return np.array(embeddings), docs, embeddings_model

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve_candidate_info(candidate_name, embeddings, docs, embeddings_model, top_k=3):
    query_embedding = np.array(embeddings_model.embed_query(candidate_name))
    scores = [cosine_similarity(query_embedding, doc_emb) for doc_emb in embeddings]
    top_indices = np.argsort(scores)[-top_k:][::-1]

    result_texts = []
    for idx in top_indices:
        text = docs[idx].page_content
        text = re.sub(f"({re.escape(candidate_name)})", r"**\1**", text, flags=re.IGNORECASE)
        result_texts.append(text[:500] + "...")
    return "\n\n".join(result_texts)

@st.cache_resource(show_spinner=False)
def create_vectorstore(docs):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

def retrieve_candidate_faiss(candidate_name, vectorstore, top_k=3):
    results = vectorstore.similarity_search(candidate_name, k=top_k)
    result_texts = []
    for doc in results:
        text = re.sub(f"({re.escape(candidate_name)})", r"**\1**", doc.page_content, flags=re.IGNORECASE)
        result_texts.append(text[:500] + "...")
    return "\n\n".join(result_texts)

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Hybrid Resume RAG (Cached)", layout="wide")
st.title("⚡ Hybrid Resume RAG Chatbot (Fast CPU + Cache)")

uploaded_file = st.file_uploader("Upload PDF Resume", type="pdf")

if uploaded_file:
    with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.info("Processing PDF...")
    docs = load_pdf_to_docs(tmp_path)

    st.subheader("First 3 PDF Chunks Preview:")
    for i, doc in enumerate(docs[:3]):
        st.write(f"**Chunk {i+1}:** {doc.page_content[:200]}...")

    candidate_names_input = st.text_input(
        "Enter candidate names (comma-separated):"
    )

    if candidate_names_input:
        candidate_names = [name.strip() for name in candidate_names_input.split(",")]
        st.info("Fetching information...")

        # Small PDF -> in-memory embeddings
        if len(docs) <= 50:
            embeddings, docs, embeddings_model = embed_documents(docs)
            for name in candidate_names:
                answer = retrieve_candidate_info(name, embeddings, docs, embeddings_model, top_k=3)
                st.subheader(f"Candidate: {name}")
                st.markdown(answer)
        # Large PDF -> FAISS vectorstore
        else:
            st.info("Large PDF detected. Building FAISS vectorstore...")
            vectorstore = create_vectorstore(docs)
            st.success("Vectorstore ready!")
            for name in candidate_names:
                answer = retrieve_candidate_faiss(name, vectorstore, top_k=3)
                st.subheader(f"Candidate: {name}")
                st.markdown(answer)
