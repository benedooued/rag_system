import os
import pandas as pd
from datasets import Dataset
from langchain_core.documents import Document
from dotenv import load_dotenv

# ===============================
# IMPORTS PROJET
# ===============================
from rag_pipeline_2 import load_rag_components, create_qa_chain
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory

# ===============================
# RAGAS (API MODERNE)
# ===============================
from ragas import evaluate
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextRecall,
    ContextPrecision
)
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory

import openai

from ragas.embeddings import OpenAIEmbeddings

# ===============================
# CONFIG ENV
# ===============================
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY est requis pour RAGAS")

openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)

# ===============================
# QUESTIONS DE TEST
# ===============================
QUESTIONS_DE_TEST = [
    "Quelle est l'avantage des recommender systems?",
    "Qui est le directeur de la société 3D SMART FACTORY ?",
    "Qui est le créateur de la blockchain?",
    "Quels sont les différents modèles de déploiement cloud?",
    "Qu'est-ce que la virtualisation?",
    "Qu'est-ce que la lemmatisation?",
    "La définition de NFS",
    "Quels sont les projets réalisés par l'étudiant Wende Benedo Ariel Ouedraogo?"
]

# ==========================================================
# PARTIE 1 — COLLECTE DES DONNÉES RAG
# ==========================================================

def collect_data_for_evaluation(qa_chain, questions):
    """
    Exécute le pipeline RAG et collecte :
    question | answer | contexts | ground_truths
    """
    data = []
    print("Démarrage de la collecte RAG...")

    for i, question in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question}")

        try:
            # ⚠️ create_retrieval_chain attend la clé "input"
            result = qa_chain.invoke({"input": question})

            answer = result.get("answer", "")
            contexts = result.get("context", [])

            data.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truths": ""  # À remplir manuellement
            })

        except Exception as e:
            print(f"Erreur sur la question '{question[:30]}...': {e}")

    df = pd.DataFrame(data)
    df.to_csv("ragas_evaluation_data_raw.csv", index=False)

    print("\nFichier créé : ragas_evaluation_data_raw.csv")
    print("➡️ Remplis manuellement la colonne 'ground_truths'")
    return df

# ==========================================================
# PARTIE 2 — ÉVALUATION RAGAS
# ==========================================================
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory

def run_ragas_evaluation(path_to_data):

    df = pd.read_csv(path_to_data)
    df["contexts"] = df["contexts"].apply(eval)
    ragas_dataset = Dataset.from_pandas(df)

    # Judge LLM
    judge_llm = llm_factory(
        provider="openai",
        model="gpt-4o",
        client=openai_client
    )

    # ✅ Judge Embeddings (MODERN & SUPPORTÉ)
    judge_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY
    )

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextRecall(llm=judge_llm),
        ContextPrecision(llm=judge_llm),
    ]

    result = evaluate(
        dataset=ragas_dataset,
        metrics=metrics
    )

    print(result)
    result.to_pandas().to_csv("ragas_evaluation_results.csv", index=False)

    # ---------- Judge Embeddings (OBLIGATOIREMENT modern) ----------
 

    judge_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )


    # ---------- Métriques ----------
    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextRecall(llm=judge_llm),
        ContextPrecision(llm=judge_llm)
    ]

    # ---------- Évaluation ----------
    result = evaluate(
        dataset=ragas_dataset,
        metrics=metrics
    )

    print("\n====== RÉSULTATS RAGAS ======")
    print(result)

    result.to_pandas().to_csv(
        "ragas_evaluation_results.csv",
        index=False
    )

    print("Résultats sauvegardés dans ragas_evaluation_results.csv")

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    # Chargement RAG
    db, llm = load_rag_components()
    if not db or not llm:
        raise RuntimeError("Impossible de charger les composants RAG")

    qa_chain = create_qa_chain(db, llm)

    # Étape A — Collecte (à faire une seule fois)
    # collect_data_for_evaluation(qa_chain, QUESTIONS_DE_TEST)

    print("\n#####################################################")
    print("### ÉTAPE MANUELLE OBLIGATOIRE ######################")
    print("#####################################################")
    print("1. Ouvrir ragas_evaluation_data_raw.csv")
    print("2. Remplir la colonne 'ground_truths'")
    print("3. Sauvegarder sous ragas_evaluation_data_complete.csv")
    print("4. Lancer l’évaluation")

    # Étape B — Évaluation
    run_ragas_evaluation("ragas_evaluation_data_complete.csv")
