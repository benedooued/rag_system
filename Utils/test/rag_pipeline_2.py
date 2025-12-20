import streamlit as st
import os
import json
from pathlib import Path
from PIL import Image
import pytesseract
import docx
from pptx import Presentation
from pypdf import PdfReader

# LangChain Imports (Correction des imports pour les versions récentes)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_huggingface import HuggingFaceEndpoint
from langchain_ollama import OllamaLLM
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate  # Correct


from dotenv import load_dotenv

load_dotenv()




# --- Configuration Globale ---
DOCS_FOLDER = os.environ.get("DOCS_FOLDER")
FAISS_PATH = os.environ.get("FAISS_PATH")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME")
LLM_MODEL = os.environ.get("LLM_MODEL")

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
BATCH_SIZE = 5000 
INDEXED_FILES_PATH = Path(".indexed_files.json")
SUPPORTED_EXTENSIONS = ["pdf", "pptx", "docx", "png", "jpg", "jpeg", "bmp", "tif", "tiff", "txt", "html"]

# --- Définition du Prompt Template pour la QA Chain (CORRECTIF de la NameError) ---
PROMPT_TEMPLATE = """
Tu es un assistant expert et factuel. Réponds à la question uniquement en utilisant le contexte fourni. 
Si la réponse n'est pas dans le contexte, dis que tu ne peux pas répondre avec les informations disponibles.
Contexte: {context}
Question: {question}
Réponse factuelle en français:
"""



# ------------------------------------------------------
# --- Fonctions Utilitaires de Suivi (.indexed_files) ---
# ------------------------------------------------------
def load_indexed_files():
    """Charge la liste des fichiers déjà indexés."""
    if INDEXED_FILES_PATH.exists():
        try:
            with open(INDEXED_FILES_PATH, 'r') as f:
                return set(json.load(f))
        except json.JSONDecodeError:
            return set() # Retourne un ensemble vide si le JSON est corrompu
    return set()

def save_indexed_files(indexed_files):
    """Sauvegarde la liste mise à jour des fichiers indexés."""
    with open(INDEXED_FILES_PATH, 'w') as f:
        json.dump(list(indexed_files), f)

# ------------------------------------------------------
# 1. Load documents from folder (avec filtrage et extraction)
# ------------------------------------------------------
def load_new_documents(folder_path, uploaded_files_names):
    """
    Charge les documents pour les fichiers listés dans uploaded_files_names.
    Retourne la liste des documents (LangChain Document) et des noms de fichiers traités.
    """
    new_docs = []
    files_to_index = []

    for filename in uploaded_files_names:
        file_path = os.path.join(folder_path, filename)
        ext = filename.lower().split('.')[-1]

        if not os.path.isfile(file_path) or ext not in SUPPORTED_EXTENSIONS:
            continue
            
        # Logique simplifiée ici : on ne traite que les fichiers qui viennent d'être uploadés,
        # la vérification d'indexation est faite après dans add_new_chunks_to_db via le .indexed_files.json
        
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
                new_docs.append(Document(page_content=text, metadata={"source": filename}))
                files_to_index.append(filename)
                
        except Exception as e:
             st.sidebar.error(f"Erreur de traitement de {filename}: {e}")

    return new_docs, files_to_index

# ------------------------------------------------------
# 2. Split documents
# ------------------------------------------------------
def split_docs(docs):
    """Découpe les documents en chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
        )
    return splitter.split_documents(docs)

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
            # Ne rien faire si c'est la première exécution et qu'il n'y a pas de fichiers
            return None 

        vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
        print(f"Base de données FAISS créée avec {len(chunks)} morceaux.")
    else:
        # Chargement de la base FAISS existante
        print("🔗 Chargement de l'index FAISS existant...")
        vectordb = FAISS.load_local(persist_directory, embeddings, allow_dangerous_deserialization=True)

        # 2. Ajout incrémentiel (append)
        if chunks:
            print(f"➕ Ajout de {len(chunks)} nouveaux morceaux à l'index...")
            
            # --- FAISS Gère l'ajout d'un seul coup (moins de problèmes de batching) ---
            vectordb.add_documents(chunks)
        else:
            print("Aucun nouveau morceau à ajouter.")
    
    # 3. Sauvegarde de l'index mis à jour sur le disque
    if chunks or (os.path.exists(persist_directory) and not os.listdir(persist_directory)):
        vectordb.save_local(persist_directory)
        print(f"💾 Index FAISS sauvegardé dans {persist_directory}.")

    # 4. Mise à jour du fichier de suivi
    if new_filenames:
        indexed_files = load_indexed_files()
        indexed_files.update(new_filenames)
        save_indexed_files(indexed_files)
        
    return vectordb
# ------------------------------------------------------
# --- Initialisation des Composants RAG ---
# ------------------------------------------------------
@st.cache_resource
def load_rag_components():
    """Charge les embeddings, la base de données vectorielle et le LLM (FAISS)."""
    
    embeddings = HuggingFaceEndpointEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        
        )
    
    # Vérifie si le dossier FAISS_PATH existe
    if not os.path.exists(FAISS_PATH):
        st.warning(f"Le dossier FAISS ({FAISS_PATH}) est vide ou n'existe pas. Veuillez indexer un fichier.")
        return None, None
        
    try:
        # Chargement de l'index FAISS à partir du disque
        db = FAISS.load_local(
            FAISS_PATH, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        st.error(f"Erreur de chargement FAISS : {e}")
        return None, None
    
    # ... (Le reste de la fonction pour charger le LLM Ollama reste le même)
    try:
        llm = OllamaLLM(model=LLM_MODEL)
    except Exception as e:
        st.error(f"Erreur de connexion Ollama : Assurez-vous que le service Ollama est démarré et que le modèle '{LLM_MODEL}' est bien 'pull'.")
        st.error(f"Détails de l'erreur : {e}")
        return None, None
    
    return db, llm

# ------------------------------------------------------
# --- Définition de la Chaîne QA ---
# ------------------------------------------------------
def create_qa_chain(db, llm):
    """Crée la chaîne de Récupération et de Question-Réponse (QA Chain)."""
    
    # Utilise la variable globale PROMPT_TEMPLATE
    qa_prompt = PromptTemplate(
        template=PROMPT_TEMPLATE, 
        input_variables=["context", "question"]
    ) 
    
    retriever = db.as_retriever(
        search_type="mmr", 
        search_kwargs={
            "k": 4,
            "lambda_mult": 0.5
        }
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt}
        
    )
    return qa_chain


# =======================================================
# --- APPLICATION STREAMLIT PRINCIPALE ---
# =======================================================

st.set_page_config(page_title=f"RAG Local ({LLM_MODEL.upper()} + FAISS)", layout="wide")
st.title(f"📚 Assistant RAG avec {LLM_MODEL.upper()} Local")

# --- BARRE LATÉRALE : UPLOAD ET INGESTION ---

st.sidebar.title("Configuration & Outils")
os.makedirs(DOCS_FOLDER, exist_ok=True) 

st.sidebar.subheader("📥 Indexation de nouvelles ressources")
uploaded_files = st.sidebar.file_uploader(
    "Téléchargez vos fichiers ici", 
    accept_multiple_files=True,
    type=SUPPORTED_EXTENSIONS
)

# Bouton pour déclencher l'ingestion
if st.sidebar.button("Ajouter à la Base Vectorielle (Incrémentiel)"):
    
    if not uploaded_files:
        st.sidebar.warning("Veuillez sélectionner des fichiers avant de cliquer sur le bouton.")
    else:
        # 1. Sauvegarde des fichiers uploadés sur le disque
        saved_filenames = []
        st.sidebar.info("Sauvegarde des fichiers...")
        for uploaded_file in uploaded_files:
            file_path = os.path.join(DOCS_FOLDER, uploaded_file.name)
            # Écrit le contenu du fichier uploadé sur le disque
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_filenames.append(uploaded_file.name)
        st.sidebar.success(f"{len(saved_filenames)} fichiers sauvegardés dans {DOCS_FOLDER}.")

        # 2. Exécution de l'ingestion (uniquement sur les fichiers sauvés)
        with st.spinner("⏳ Démarrage de l'extraction et de l'ajout incrémentiel..."):
            
            # Charge et traite les documents qui viennent d'être sauvegardés
            new_docs, files_to_index = load_new_documents(DOCS_FOLDER, uploaded_files_names=saved_filenames)
            
            if new_docs:
                chunks = split_docs(new_docs)
                # Ajout des nouveaux chunks à la DB existante
                add_new_chunks_to_db(chunks, files_to_index, persist_directory=FAISS_PATH)
                
                st.sidebar.success(f"🎉 Ajout incrémentiel terminé. {len(chunks)} morceaux indexés !")
                
                # Force le rechargement des composants RAG mis en cache
                st.cache_resource.clear()
                st.rerun()
            else:
                 st.sidebar.warning("Aucun contenu extractible trouvé dans les fichiers téléchargés.")


# --- AFFICHAGE PRINCIPAL : QA ---

db, llm = load_rag_components()

if db and llm:
    qa_chain = create_qa_chain(db, llm)
    
    # ... (Reste de l'interface de QA, inchangé) ...
    query = st.text_input("Posez votre question sur les documents ingérés :", key="query_input")

    if query:
        with st.spinner(f"⏳ Recherche de la réponse avec {LLM_MODEL}..."):
            # Correction : Utilisation de la méthode standard 'invoke'
            result = qa_chain.invoke({"query": query})
            
            st.subheader("Réponse de l'Assistant :")
            st.success(result["result"])
            
            st.subheader("Sources de la Réponse (Top 3 Chunks) :")
            for doc in result["source_documents"]:
                st.markdown(f"> **Source :** `{doc.metadata.get('source', 'Inconnue')}`")
                st.code(doc.page_content[:200] + '...')

# Instructions
st.sidebar.markdown("---")
st.sidebar.subheader("Instructions")
st.sidebar.info(
    f"1. **LLM :** Lancez Ollama (`ollama run {LLM_MODEL}`).\n"
    f"2. **Upload :** Téléchargez vos fichiers ci-dessus et cliquez sur 'Ajouter...'.\n"
    f"3. **QA :** Posez votre question."
)