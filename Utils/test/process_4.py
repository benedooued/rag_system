import os
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
# File processing libraries
import pytesseract
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
import docx
import json


from dotenv import load_dotenv

load_dotenv()



# --- Configurations Globales ---
# Correction 2 : Ajout des constantes manquantes

DOCS_FOLDER = os.environ.get("DOCS_FOLDER")
FAISS_PATH = os.environ.get("FAISS_PATH")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME")
LLM_MODEL = os.environ.get("LLM_MODEL")

INDEXED_FILES_PATH = Path(".indexed_files.json")
SUPPORTED_EXTENSIONS = ["pdf", "pptx", "docx", "png", "jpg", "jpeg", "bmp", "tif", "tiff", "txt", "html"]
BATCH_SIZE = 5000 

# --- Configurations de Chunking (Ajustées pour les fiches courtes) ---
CHUNK_SIZE = 400    # Taille du chunk en caractères (peut être réduit à 300)
CHUNK_OVERLAP = 80  # Chevauchement (laissé à 50 pour une sécurité minimale)

# ------------------------------------------------------
# Fonction utilitaire pour gérer la liste des fichiers déjà traités
# ------------------------------------------------------
def load_indexed_files():
    """Charge la liste des fichiers déjà indexés depuis un fichier JSON."""
    if INDEXED_FILES_PATH.exists():
        with open(INDEXED_FILES_PATH, 'r') as f:
            return set(json.load(f))
    return set()

def save_indexed_files(indexed_files):
    """Sauvegarde la liste mise à jour des fichiers indexés."""
    with open(INDEXED_FILES_PATH, 'w') as f:
        json.dump(list(indexed_files), f)

# ------------------------------------------------------
# 1. Load documents from folder (avec filtrage)
# ------------------------------------------------------
def load_new_documents(folder_path="Documents"):
    """
    Charge les documents NOUVEAUX ou MODIFIÉS à partir du dossier.
    Retourne la liste des documents et la liste des noms de fichiers traités.
    """
    new_docs = []
    indexed_files = load_indexed_files()
    files_to_index = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = filename.lower().split('.')[-1]

        if not os.path.isfile(file_path):
            continue
            
        # Vérifie si l'extension est supportée ET si le fichier est déjà indexé
        if ext not in SUPPORTED_EXTENSIONS:
            print(f"⚠ Ignoré (unsupported): {filename}")
            continue
            
        # LOGIQUE D'INDEXATION INCRÉMENTIELLE
        if filename in indexed_files:
            # Pour l'instant, on ignore les fichiers déjà indexés (pas de détection de modification)
            continue 

        # --- Extraction des données pour les nouveaux fichiers ---
        text = ""
        try:
            if ext == "pdf":
                reader = PdfReader(file_path)
                text = "\n".join([page.extract_text() or "" for page in reader.pages])
            elif ext == "pptx":
                prs = Presentation(file_path)
                text = "\n".join(
                    [shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text")]
                )
            elif ext == "docx":
                doc = docx.Document(file_path)
                text = "\n".join([p.text for p in doc.paragraphs])
            elif ext in ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]:
                text = pytesseract.image_to_string(Image.open(file_path))
            elif ext in ["txt", "html"]:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()

            if text.strip():
                text = text.replace("\x00", "").strip()
                new_docs.append(
                    Document(
                        page_content=text, 
                        metadata={
                            "source": filename,
                            "extension": ext,
                            "doc_type": ext,
                            }
                        
                    )
                )
                files_to_index.append(filename)
                
        except Exception as e:
             print(f"Erreur de traitement de {filename}: {e}")

    return new_docs, files_to_index

# ------------------------------------------------------
# 2. Split documents
# ------------------------------------------------------
def split_docs(docs):
    """Découpe les documents en chunks."""
    # Le reste du code reste inchangé
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_documents(docs)




# ------------------------------------------------------
# 3. Generate embeddings & ADD TO DB (Utilisation de FAISS)
# ------------------------------------------------------
def add_new_chunks_to_db(chunks, new_filenames, persist_directory=FAISS_PATH):
    
    embeddings = HuggingFaceEndpointEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        
        )
    
    # 1. Vérification et Création/Chargement de la DB FAISS
    if not os.path.exists(persist_directory) or not os.listdir(persist_directory):
        # Création initiale si l'index n'existe pas
        if not chunks:
            print("ℹ️ Pas de documents pour la création initiale.")
            return None 

        print("💾 Création initiale de la base de données FAISS...")
        vectordb = FAISS.from_documents(
            documents=chunks, 
            embedding=embeddings
        )
    else:
        # Chargement de la base FAISS existante
        print("🔗 Chargement de l'index FAISS existant...")
        # L'argument allow_dangerous_deserialization=True est crucial pour les indices complexes
        vectordb = FAISS.load_local(
            persist_directory, 
            embeddings, 
            allow_dangerous_deserialization=True
        )

        # 2. Ajout incrémentiel (append)
        if chunks:
            print(f"➕ Ajout de {len(chunks)} nouveaux morceaux à l'index...")
            
            # Utilisation du batching pour l'ajout à FAISS (sécurité, bien que FAISS soit robuste)
            for i in range(0, len(chunks), BATCH_SIZE):
                batch_chunks = chunks[i:i + BATCH_SIZE]
                print(f"   -> Ajout du lot {i//BATCH_SIZE + 1} ({len(batch_chunks)} morceaux)...")
                vectordb.add_documents(batch_chunks)
        else:
            print("Aucun nouveau morceau à ajouter.")
    
    # 3. Sauvegarde de l'index mis à jour sur le disque
    if 'vectordb' in locals() and (chunks or not os.listdir(persist_directory)):
        vectordb.save_local(persist_directory)
        print(f"💾 Index FAISS sauvegardé dans {persist_directory}.")
    
    # 4. Mise à jour du fichier de suivi
    if new_filenames:
        indexed_files = load_indexed_files()
        indexed_files.update(new_filenames)
        save_indexed_files(indexed_files)
        
    return vectordb


# ------------------------------------------------------
# MAIN PIPELINE (pour le test autonome)
# ------------------------------------------------------
if __name__ == "__main__":
    
    # Crée le dossier des documents s'il n'existe pas
    os.makedirs(DOCS_FOLDER, exist_ok=True) 

    print("📄 Vérification des nouveaux documents...")
    new_docs, files_to_index = load_new_documents(DOCS_FOLDER)

    if not new_docs:
        print("ℹ️ Aucun nouveau document à indexer. Le RAG utilisera l'index existant.")
    else:
        print(f"Loaded {len(new_docs)} NOUVEAUX documents. Splitting...")
        chunks = split_docs(new_docs)

        print(f"Generated {len(chunks)} new chunks. Embedding and ADDING to DB...")
        vectordb = add_new_chunks_to_db(chunks, files_to_index)

        if vectordb:
            print("✅ Vector DB mis à jour avec les nouveaux documents. Index FAISS prêt.")
        else:
            print("❌ Problème lors de la création ou de la mise à jour de la base de données vectorielle.")