"""PDF question answering with Retrieval-Augmented Generation (RAG)."""
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

app = FastAPI(title="PDF Question Answering (RAG)")
store = {"chunks": [], "vectors": None}


@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@lru_cache
def llm():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = "google/flan-t5-base"
    return AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name)


def split_text(text, size=120, overlap=30):
    """Split text into overlapping chunks of words."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step) if words]


def embed(texts):
    return np.asarray(embedder().encode(texts, normalize_embeddings=True))


def retrieve(question, k=3):
    """Return the k chunks most similar to the question (cosine similarity)."""
    scores = store["vectors"] @ embed([question])[0]
    best = np.argsort(scores)[::-1][:k]
    return [store["chunks"][i] for i in best]


def generate(question, context):
    tokenizer, model = llm()
    prompt = (
        "Answer the question using only the context. "
        "If the answer is not there, say you do not know.\n"
        f"Question: {question}\nContext: {context}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(**inputs, max_new_tokens=120)
    return tokenizer.decode(output[0], skip_special_tokens=True)


class Question(BaseModel):
    question: str


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        text = " ".join(page.extract_text() or "" for page in PdfReader(file.file).pages)
    except Exception:
        raise HTTPException(400, "Could not read this file. Upload a valid PDF.")
    chunks = split_text(text)
    if not chunks:
        raise HTTPException(400, "No selectable text found in this PDF.")
    store["vectors"] = embed(chunks)
    store["chunks"] = chunks
    return {"chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question):
    if store["vectors"] is None:
        raise HTTPException(400, "Upload a PDF first.")
    sources = retrieve(body.question)
    # Shorten each chunk so that all three fit in the model's input limit
    context = "\n".join(" ".join(s.split()[:90]) for s in sources)
    return {"answer": generate(body.question, context), "sources": sources}
