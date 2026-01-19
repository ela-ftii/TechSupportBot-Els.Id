from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def build_index(texts):
    embeddings = model.encode(texts)
    return embeddings

def search(query, texts, embeddings, k=3):
    q_emb = model.encode([query])[0]
    scores = np.dot(embeddings, q_emb)
    top_k = scores.argsort()[-k:][::-1]
    return [texts[i] for i in top_k]
