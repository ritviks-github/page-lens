from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import requests
from sentence_transformers import SentenceTransformer
import torch
import faiss
import numpy as np

# Define input model
class QueryRequest(BaseModel):
    page_content: str
    question: str

app = FastAPI()

# Allow extension to talk to backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for dev; restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Hardcoded Gemini API key (NOT RECOMMENDED for production)
GEMINI_API_KEY = "YOUR KEY GOES HERE"
GEMINI_MODEL = "gemini-1.5-flash"
model = SentenceTransformer("intfloat/e5-small-v2")

def chunk_text(text: str, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def embed_chunks(chunks):
    """
    Generate embeddings for a list of chunks using e5-small-v2.
    Returns a tensor [num_chunks, embedding_dim].
    """
    # E5 models expect "query:" or "passage:" prefixes
    passages = [f"passage: {c}" for c in chunks]
    embeddings = model.encode(passages, convert_to_tensor=True, show_progress_bar=False)
    return embeddings

def embed_query(query: str):
    """Embed the user query as numpy array for FAISS."""
    emb = model.encode(f"query: {query}", convert_to_tensor=True)
    return emb.cpu().numpy()

def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (cosine similarity if normalized)
    faiss.normalize_L2(embeddings)  # normalize for cosine
    index.add(embeddings)
    return index

def retrieve_top_k(query, chunks, index, k=3):
    q_emb = embed_query(query).reshape(1, -1).astype("float32")  # ensure numpy float32
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, k)

    results = []
    for i, idx in enumerate(indices[0]):
        results.append((chunks[idx], float(scores[0][i])))
    return results


@app.post("/ask")
async def ask_question(data: QueryRequest):
    try:
        # Step 1: Chunk page content
        chunks = chunk_text(data.page_content, chunk_size=800, overlap=100)

        # Step 2: Embed chunks
        chunk_embeddings = embed_chunks(chunks).cpu().numpy()

        # Step 3: Build FAISS index
        index = build_faiss_index(chunk_embeddings)

        # Step 4: Retrieve top-k chunks
        top_chunks = retrieve_top_k(data.question, chunks, index, k=3)

        # Combine retrieved context
        context = "\n\n".join([c for c, _ in top_chunks])

        # Step 5: Call Gemini API with context + query
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "contents": [
                {"parts": [
                    {"text": f"Use the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {data.question}"}
                ]}
            ]
        }

        r = requests.post(url, json=payload)
        r.raise_for_status()
        resp_json = r.json()
        answer = resp_json.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "No answer returned.")

    except Exception as e:
        answer = f"Error: {str(e)}"

    return {"answer": answer}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
