import os
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# File processing libraries
import pytesseract
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
import docx

# ------------------------------------------------------
# 1. Load documents from folder
# ------------------------------------------------------
def load_documents(folder_path="Documents"):
    docs = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = filename.lower().split('.')[-1]

        # PDF
        if ext == "pdf":
            reader = PdfReader(file_path)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            docs.append(Document(page_content=text, metadata={"source": filename}))

        # PPTX
        elif ext == "pptx":
            prs = Presentation(file_path)
            text = "\n".join(
                [shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text")]
            )
            docs.append(Document(page_content=text, metadata={"source": filename}))

        # Word
        elif ext == "docx":
            doc = docx.Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])
            docs.append(Document(page_content=text, metadata={"source": filename}))

        # Images for OCR
        elif ext in ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]:
            text = pytesseract.image_to_string(Image.open(file_path))
            docs.append(Document(page_content=text, metadata={"source": filename}))

        # Plain text
        elif ext in ["txt", "html"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            docs.append(Document(page_content=text, metadata={"source": filename}))

        else:
            print(f"⚠ Ignored (unsupported): {filename}")

    return docs

# ------------------------------------------------------
# 2. Split documents
# ------------------------------------------------------
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    return splitter.split_documents(docs)

# ------------------------------------------------------
# 3. Generate embeddings
# ------------------------------------------------------
def embed_chunks(chunks, persist_directory="vector_db"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectordb.persist()
    return vectordb

# ------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------
if __name__ == "__main__":
    print("📄 Loading documents...")
    docs = load_documents("Documents")

    print(f"Loaded {len(docs)} documents. Splitting...")
    chunks = split_docs(docs)

    print(f"Generated {len(chunks)} chunks. Embedding...")
    vectordb = embed_chunks(chunks)

    print("✅ Vector DB is ready.")
