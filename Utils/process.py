import os
# from pathlib import Path # Non utilisé dans le code fourni, peut être retiré
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Librairies de traitement de fichiers
import pytesseract
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
import docx

# --- Configuration ---
# Définissez le chemin vers l'exécutable Tesseract si nécessaire, par exemple sur Windows
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


# ------------------------------------------------------
# 1. Chargement et Extraction des documents
# ------------------------------------------------------
def load_documents(folder_path="Documents"):
    """
    Charge les documents à partir d'un dossier spécifié, 
    en utilisant des extracteurs spécifiques pour chaque type de fichier.
    Inclut l'OCR pour les fichiers image.
    """
    docs = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = filename.lower().split('.')[-1]

        # S'assurer que c'est un fichier et non un dossier
        if not os.path.isfile(file_path):
            continue

        text = ""
        
        # PDF (Extraction de texte standard)
        if ext == "pdf":
            try:
                reader = PdfReader(file_path)
                # Utilise une compréhension de liste pour extraire le texte de chaque page
                text = "\n".join([page.extract_text() or "" for page in reader.pages])
            except Exception as e:
                print(f"Erreur lors du traitement du PDF {filename}: {e}")

        # PPTX (Extraction du texte des slides)
        elif ext == "pptx":
            try:
                prs = Presentation(file_path)
                # Extrait le texte de toutes les formes sur toutes les slides
                text = "\n".join(
                    [shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text")]
                )
            except Exception as e:
                print(f"Erreur lors du traitement du PPTX {filename}: {e}")

        # DOCX (Extraction du texte des paragraphes)
        elif ext == "docx":
            try:
                doc = docx.Document(file_path)
                text = "\n".join([p.text for p in doc.paragraphs])
            except Exception as e:
                print(f"Erreur lors du traitement du DOCX {filename}: {e}")

        # Images pour OCR (Reconnaissance Optique de Caractères)
        elif ext in ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]:
            try:
                # Ouvre l'image et utilise Tesseract pour extraire le texte
                text = pytesseract.image_to_string(Image.open(file_path))
            except Exception as e:
                print(f"Erreur lors de l'OCR de l'image {filename}: {e}. (Tesseract installé ?)")

        # Texte brut / HTML
        elif ext in ["txt", "html"]:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except Exception as e:
                print(f"Erreur lors de la lecture du fichier texte {filename}: {e}")

        # Ajout du document si du texte a été extrait
        if text:
            docs.append(Document(page_content=text, metadata={"source": filename}))
        else:
            print(f"⚠ Ignoré (vide ou non supporté): {filename}")

    return docs

# ------------------------------------------------------
# 2. Découpage des documents (Chunking)
# ------------------------------------------------------
def split_docs(docs):
    """
    Découpe les documents chargés en petits morceaux ('chunks') pour le RAG.
    """
    # RecursiveCharacterTextSplitter essaie de splitter par différents séparateurs (paragraphe, ligne, etc.)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,        # Taille maximale de chaque chunk (en caractères)
        chunk_overlap=150      # Chevauchement pour conserver le contexte
    )
    return splitter.split_documents(docs)

# ------------------------------------------------------
# 3. Vectorisation et Stockage (Embeddings & ChromaDB)
# ------------------------------------------------------
def embed_chunks(chunks, persist_directory="vector_db"):
    """
    Crée les embeddings des chunks et les stocke dans la base de données vectorielle Chroma.
    """
    print("⚙️ Chargement du modèle d'embedding 'all-MiniLM-L6-v2'...")
    # Modèle Sentence Transformer léger et très performant pour la recherche de similarité sémantique
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print(f"💾 Création/Mise à jour de l'index vectoriel dans : {persist_directory}...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    # Persist() s'assure que les données sont écrites sur le disque
    vectordb.persist() 
    return vectordb

# ------------------------------------------------------
# PIPELINE PRINCIPAL (MAIN)
# ------------------------------------------------------
if __name__ == "__main__":
    DOCS_FOLDER = "Documents"
    
    # Création du dossier Documents/ s'il n'existe pas
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        print(f"Dossier '{DOCS_FOLDER}' créé. Placez-y vos documents.")
        # Sortie si le dossier est vide
        print("Fin du script. Veuillez ajouter des documents pour l'ingestion.")
    elif not os.listdir(DOCS_FOLDER):
        print(f"Le dossier '{DOCS_FOLDER}' est vide. Veuillez y ajouter des documents.")
    else:
        print(f"📄 Chargement des documents depuis le dossier {DOCS_FOLDER}...")
        docs = load_documents(DOCS_FOLDER)

        if docs:
            print(f"Loaded {len(docs)} documents. Splitting...")
            chunks = split_docs(docs)

            print(f"Generated {len(chunks)} chunks. Embedding...")
            vectordb = embed_chunks(chunks)

            print("🎉 Vector DB est prêt dans le dossier 'vector_db/'")
        else:
             print("Aucun document avec du contenu extractible trouvé.")