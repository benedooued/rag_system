import streamlit as st
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama 
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import os

# --- Configuration ---
# Le chemin doit correspondre à celui utilisé dans votre script d'ingestion (par défaut: chroma_db/)
CHROMA_PATH = "vector_db/" # Attention, j'utilise "vector_db/" car c'était celui de votre dernier script d'ingestion. Vérifiez lequel est le bon.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" # Correspond au modèle utilisé dans l'ingestion
LLM_MODEL = "qwen3:8b"

# --- Initialisation du RAG (mis en cache pour la performance) ---

@st.cache_resource
def load_rag_components():
    """Charge les embeddings, la base de données vectorielle et le LLM."""
    
    # 1. Charger les Embeddings
    embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # 2. Charger la base de données Chroma
    if not os.path.exists(CHROMA_PATH):
        st.error(f"Erreur: Le dossier ChromaDB ({CHROMA_PATH}) n'a pas été trouvé. Veuillez exécuter l'ingestion.")
        return None, None
        
    db = Chroma(
        persist_directory=CHROMA_PATH, 
        embedding_function=embeddings
    )
    
    # 3. Charger le LLM Local (via Ollama)
    try:
        llm = Ollama(model=LLM_MODEL)
    except Exception as e:
        st.error(f"Erreur de connexion Ollama : Assurez-vous que le service Ollama est démarré et que le modèle '{LLM_MODEL}' est bien 'pull'.")
        st.error(f"Détails de l'erreur : {e}")
        return None, None
    
    return db, llm

# --- Définition du Prompt Template pour la QA Chain ---
PROMPT_TEMPLATE = """
Tu es un assistant expert et factuel. Réponds à la question uniquement en utilisant le contexte fourni. 
Si la réponse n'est pas dans le contexte, dis que tu ne peux pas répondre avec les informations disponibles.
Contexte: {context}
Question: {question}
Réponse factuelle en français:
"""

def create_qa_chain(db, llm):
    """Crée la chaîne de Récupération et de Question-Réponse (QA Chain)."""
    
    qa_prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    
    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    # Création de la Chaîne RetrievalQA
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt}
    )
    return qa_chain

# --- Application Streamlit ---

st.set_page_config(page_title="RAG Local (Qwen 3 + ChromaDB)")
st.title("📚 Assistant RAG avec Qwen 3 Local")

db, llm = load_rag_components()

if db and llm:
    qa_chain = create_qa_chain(db, llm)
    
    # Champ de saisie pour la question
    query = st.text_input("Posez votre question sur les documents ingérés :")

    if query:
        with st.spinner(f"⏳ Recherche de la réponse avec {LLM_MODEL}..."):
            # Exécution de la Chaîne RAG
            result = qa_chain({"query": query})
            
            # Affichage de la Réponse
            st.subheader("Réponse de l'Assistant :")
            st.success(result["result"])
            
            # Affichage des Sources (pour la vérification)
            st.subheader("Sources de la Réponse (Top 3 Chunks) :")
            for doc in result["source_documents"]:
                st.markdown(f"> **Source :** `{doc.metadata.get('source', 'Inconnue')}`")
                st.code(doc.page_content[:200] + '...')

# Instructions
st.sidebar.markdown("## Instructions")
st.sidebar.info(
    f"* **Étape 1 :** Assurez-vous d'avoir lancé Ollama (ex: `ollama run {LLM_MODEL}`).\n"
    f"* **Étape 2 :** Exécutez le script d'ingestion pour préparer la base de données `{CHROMA_PATH}`.\n"
    "* **Étape 3 :** Lancez cette application Streamlit (ex: `streamlit run Utils/rag_pipeline.py`)"
)