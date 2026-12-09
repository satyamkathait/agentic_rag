import os
from typing import TypedDict, Annotated

import streamlit as st
import streamlit.components.v1 as components

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


# ---------------------------------------------------------------------
# STREAMLIT CONFIGURATION + GROQ API KEY
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Campus Assistant",
    page_icon="🎓",
    layout="wide"
)

load_dotenv()

# Works locally with .env and on Streamlit Community Cloud with Secrets.
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        groq_api_key = None

if not groq_api_key:
    st.error(
        "GROQ_API_KEY is missing. Add it to your local .env file "
        "or Streamlit Cloud → App settings → Secrets."
    )
    st.stop()


# ---------------------------------------------------------------------
# BACKEND: ORIGINAL RAG + LANGGRAPH LOGIC
# Cached so PDFs, embeddings, and the graph are not rebuilt on every
# Streamlit interaction.
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading college documents and preparing the assistant...")
def load_backend(api_key: str):

    # Step 1: building RAG retrievers
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2"
    )

    def build_retriver(pdf_path: str):
        loader = PyPDFLoader(pdf_path)
        document = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(document)

        vectorstore = FAISS.from_documents(chunks, embeddings)

        return vectorstore.as_retriever(search_kwargs={"k": 4})

    acedemic_retriever = build_retriver("academics_handbook.pdf")
    fee_retriever = build_retriver("fee_structure.pdf")

    # Step 2: LLM (API key supplied from .env or Streamlit Secrets)
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3,
        api_key=api_key
    )

    # Step 3: state
    class State(TypedDict):
        programme: str
        messages: Annotated[list, add_messages]
        query_type: str
        retrieved_context: str

    # Nodes
    def classifier_node(state: State) -> dict:
        """Look at the latest user message and decide which path to take."""
