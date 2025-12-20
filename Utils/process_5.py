import os
from pathlib import Path
import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings

# Nouvelles librairies pour Web et YouTube
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import YoutubeLoader # Plus standard que yt_dlp pour les transcripts
from langchain_community.document_loaders import YoutubeLoader


# File processing libraries
import pytesseract
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
import docx
import time
import os
# Fix pour l'avertissement USER_AGENT
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

from langchain_community.document_loaders import YoutubeLoader, WebBaseLoader
# Supprimez la ligne : from langchain_yt_dlp.youtube_loader import YoutubeLoaderDL
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"

from dotenv import load_dotenv

load_dotenv()

# --- Configurations Globales ---
DOCS_FOLDER = os.environ.get("DOCS_FOLDER", "Documents")
FAISS_PATH = os.environ.get("FAISS_PATH", "faiss_index")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME")
INDEXED_FILES_PATH = Path(".indexed_files.json")
SUPPORTED_EXTENSIONS = ["pdf", "pptx", "docx", "png", "jpg", "jpeg", "bmp", "tif", "tiff", "txt", "html"]


CHUNK_SIZE = 400 
CHUNK_OVERLAP = 80 
BATCH_SIZE = 5000 


def load_indexed_files():
    if INDEXED_FILES_PATH.exists():
        with open(INDEXED_FILES_PATH, 'r') as f:
            return set(json.load(f))
    return set()

def save_indexed_files(indexed_files):
    with open(INDEXED_FILES_PATH, 'w') as f:
        json.dump(list(indexed_files), f)


def load_web_url(url):
    """Extrait le texte d'une page Web."""
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        # On ajoute l'URL dans les métadonnées pour la source
        for doc in docs:
            doc.metadata["source"] = url
            doc.metadata["doc_type"] = "web"
        return docs
    except Exception as e:
        print(f"❌ Erreur lors du chargement de l'URL {url}: {e}")
        return []



def load_youtube_video(url):
    """Extrait la transcription d'une vidéo YouTube de manière propre."""
    try:
        # On extrait l'ID de la vidéo depuis l'URL (YouTubeLoader le fait aussi en interne)
        loader = YoutubeLoader.from_youtube_url(
            url, 
            add_video_info=True, 
            language=["fr", "en"],
            translation="fr"
        )
        docs = loader.load()
        
        for doc in docs:
            doc.metadata["doc_type"] = "youtube"
            doc.metadata["source"] = url
        return docs
    except Exception as e:
        # Si le blocage persiste, on affiche un message clair
        if "Could not retrieve a transcript" in str(e):
            print(f"❌ YouTube bloque l'accès aux sous-titres pour : {url}")
        else:
            print(f"❌ Erreur YouTube ({url}): {e}")
        return []

def load_new_documents(folder_path="Documents"):
    new_docs = []
    indexed_files = load_indexed_files()
    files_to_index = []

    if not os.path.exists(folder_path):
        return [], []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = filename.lower().split('.')[-1]

        if not os.path.isfile(file_path) or ext not in SUPPORTED_EXTENSIONS or filename in indexed_files:
            continue

        text = ""
        try:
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

            if text.strip():
                new_docs.append(Document(page_content=text.strip(), metadata={"source": filename, "doc_type": ext}))
                files_to_index.append(filename)
        except Exception as e:
            print(f"Erreur de traitement de {filename}: {e}")

    return new_docs, files_to_index


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_documents(docs)


def add_new_chunks_to_db(chunks, new_identifiers, persist_directory=FAISS_PATH):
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
    
    if 'vectordb' in locals():
        vectordb.save_local(persist_directory)
        if new_identifiers:
            indexed_files = load_indexed_files()
            indexed_files.update(new_identifiers)
            save_indexed_files(indexed_files)
    return vectordb


if __name__ == "__main__":
    os.makedirs(DOCS_FOLDER, exist_ok=True) 
    
    all_new_docs = []
    identifiers = []

    # 1. Traitement des fichiers locaux
    docs_fichiers, names_fichiers = load_new_documents(DOCS_FOLDER)
    all_new_docs.extend(docs_fichiers)
    identifiers.extend(names_fichiers)

    # 2. EXEMPLE : Traitement d'URL Web (à dynamiser via Streamlit plus tard)
    urls_to_process = [
        "https://www.geeksforgeeks.org/machine-learning/neural-networks-a-beginners-guide/",
        "https://en.wikipedia.org/wiki/Neural_network_(machine_learning)",
        "https://flower.ai/docs/framework/tutorial-series-what-is-federated-learning.html"
        
        ] # Remplir avec des liens pour tester
    for url in urls_to_process:
        if url not in load_indexed_files():
            web_docs = load_web_url(url)
            all_new_docs.extend(web_docs)
            identifiers.append(url)

    
    yt_urls = [
        "https://www.youtube.com/watch?v=cqDQV5g7zHo"
        
        ] 
    for yt_url in yt_urls:
        time.sleep(20)
        if yt_url not in load_indexed_files():
            yt_docs = load_youtube_video(yt_url)
            all_new_docs.extend(yt_docs)
            identifiers.append(yt_url)

    if all_new_docs:
        print(f"🚀 Indexation de {len(all_new_docs)} nouveaux documents (Mixte)...")
        chunks = split_docs(all_new_docs)
        add_new_chunks_to_db(chunks, identifiers)
        print("✅ Base de données mise à jour.")
    else:
        print("ℹ️ Rien de nouveau à indexer.")
