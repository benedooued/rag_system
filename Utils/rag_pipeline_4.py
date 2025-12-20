import streamlit as st
import os
import json
import time
from pathlib import Path
from PIL import Image
import pytesseract
import docx
from pptx import Presentation
from pypdf import PdfReader

# --- NOUVEAUX IMPORTS ---
from langchain_community.document_loaders import WebBaseLoader, YoutubeLoader
# Configuration du User Agent pour éviter certains blocages
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# LangChain Imports
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv

load_dotenv()

# --- Configuration Globale ---
DOCS_FOLDER = os.environ.get("DOCS_FOLDER", "Documents")
FAISS_PATH = os.environ.get("FAISS_PATH", "faiss_index")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME")
LLM_MODEL = os.environ.get("LLM_MODEL")

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
INDEXED_FILES_PATH = Path(".indexed_files.json")
SUPPORTED_EXTENSIONS = ["pdf", "pptx", "docx", "png", "jpg", "jpeg", "bmp", "tif", "tiff", "txt", "html"]

# --- Prompts ---
PROMPT_TEMPLATE = """
Tu es un assistant expert et factuel. Réponds à la question uniquement en utilisant le contexte fourni. 
Si la réponse n'est pas dans le contexte, dis que tu ne peux pas répondre avec les informations disponibles.
Contexte: {context}
Question: {input} 
Réponse factuelle en français:
"""

QUERY_REWRITE_PROMPT = "Reformule la question suivante pour qu’elle soit claire et optimisée pour la recherche technique: {question}"



def load_web_url(url):
    """Charge le contenu d'une page Web."""
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = url
            doc.metadata["doc_type"] = "web"
        return docs
    except Exception as e:
        st.error(f"Erreur Web ({url}): {e}")
        return []

def load_youtube_video(url):
    """Charge la transcription d'une vidéo YouTube."""
    try:
        # Utilisation de YoutubeLoader (nécessite youtube-transcript-api)
        loader = YoutubeLoader.from_youtube_url(
            url, add_video_info=True, language=["fr", "en"]
        )
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = url
            doc.metadata["doc_type"] = "youtube"
        return docs
    except Exception as e:
        st.error(f"Erreur YouTube ({url}): {e}")
        return []

# ------------------------------------------------------
# --- Fonctions Utilitaires de Suivi ---
# ------------------------------------------------------
def load_indexed_files():
    if INDEXED_FILES_PATH.exists():
        try:
            with open(INDEXED_FILES_PATH, 'r') as f:
                return set(json.load(f))
        except:
            return set()
    return set()

def save_indexed_files(indexed_files):
    with open(INDEXED_FILES_PATH, 'w') as f:
        json.dump(list(indexed_files), f)


def extract_text_from_file(file_path, ext):
    text = ""
    if ext == "pdf":
        reader = PdfReader(file_path)
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
    elif ext == "pptx":
        prs = Presentation(file_path)
        text = "\n".join([shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text")])
    elif ext == "docx":
        doc = docx.Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
    elif ext in ["png", "jpg", "jpeg"]:
        text = pytesseract.image_to_string(Image.open(file_path)) 
    elif ext in ["txt", "html"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text


def add_new_chunks_to_db(chunks, identifiers, persist_directory=FAISS_PATH):
    embeddings = HuggingFaceEndpointEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    
    if not os.path.exists(persist_directory) or not os.listdir(persist_directory):
        if not chunks: return None
        vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
    else:
        vectordb = FAISS.load_local(persist_directory, embeddings, allow_dangerous_deserialization=True)
        if chunks:
            vectordb.add_documents(chunks)
    
    vectordb.save_local(persist_directory)
    indexed_files = load_indexed_files()
    indexed_files.update(identifiers)
    save_indexed_files(indexed_files)
    return vectordb


@st.cache_resource
def load_rag_components():
    embeddings = HuggingFaceEndpointEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    )
    if not os.path.exists(FAISS_PATH):
        return None, None
    db = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    llm = OllamaLLM(model=LLM_MODEL)
    return db, llm

# =======================================================
# --- INTERFACE STREAMLIT ---
# =======================================================

st.set_page_config(page_title="RAG Multi-Source", layout="wide")
st.title(f"📚 Assistant RAG Hybride ({LLM_MODEL})")

# --- BARRE LATÉRALE ---
st.sidebar.title("📥 Ingestion de données")
os.makedirs(DOCS_FOLDER, exist_ok=True)

# 1. Upload de fichiers
uploaded_files = st.sidebar.file_uploader("Fichiers (PDF, Docx, Images...)", accept_multiple_files=True, type=SUPPORTED_EXTENSIONS)

# 2. URLs Web
web_url = st.sidebar.text_input("🔗 URL Site Web (http...)")

# 3. Vidéo YouTube
yt_url = st.sidebar.text_input("🎥 URL YouTube")

if st.sidebar.button("Indexer les ressources"):
    all_new_docs = []
    processed_identifiers = []
    indexed_files = load_indexed_files()

    with st.spinner("Processing..."):
        # Traitement Fichiers
        if uploaded_files:
            for f in uploaded_files:
                if f.name not in indexed_files:
                    path = os.path.join(DOCS_FOLDER, f.name)
                    with open(path, "wb") as tmp_file:
                        tmp_file.write(f.getbuffer())
                    txt = extract_text_from_file(path, f.name.split('.')[-1].lower())
                    if txt:
                        all_new_docs.append(Document(page_content=txt, metadata={"source": f.name}))
                        processed_identifiers.append(f.name)

        # Traitement Web
        if web_url and web_url not in indexed_files:
            web_docs = load_web_url(web_url)
            if web_docs:
                all_new_docs.extend(web_docs)
                processed_identifiers.append(web_url)

        # Traitement YouTube
        if yt_url and yt_url not in indexed_files:
            yt_docs = load_youtube_video(yt_url)
            if yt_docs:
                all_new_docs.extend(yt_docs)
                processed_identifiers.append(yt_url)

        # Finalisation
        if all_new_docs:
            splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            chunks = splitter.split_documents(all_new_docs)
            add_new_chunks_to_db(chunks, processed_identifiers)
            st.sidebar.success(f"✅ {len(processed_identifiers)} ressources ajoutées !")
            st.cache_resource.clear()
            st.rerun()
        else:
            st.sidebar.warning("Rien à ajouter ou ressources déjà indexées.")


db, llm = load_rag_components()

if db and llm:
    query = st.text_input("Posez votre question :")
    if query:
        # Retrieval
        retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 5})
        
        # Chain
        qa_prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
        combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(retriever, combine_docs_chain)
        
        with st.spinner("Réflexion..."):
            response = rag_chain.invoke({"input": query})
            
        st.subheader("🤖 Réponse")
        st.write(response["answer"])
        
        with st.expander("🔍 Sources consultées"):
            for doc in response["context"]:
                st.write(f"**Source:** {doc.metadata.get('source')} | **Type:** {doc.metadata.get('doc_type', 'file')}")
                st.caption(doc.page_content[:250] + "...")
else:
    st.info("Veuillez indexer des documents pour commencer.")