from functools import lru_cache
from app.data.devices import DOCUMENTS

@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('BAAI/bge-small-en-v1.5')

@lru_cache(maxsize=1)
def document_embeddings():
    return get_encoder().encode(DOCUMENTS, normalize_embeddings=True)

def dense_rank(query: str) -> list[int]:
    vector = get_encoder().encode(query, normalize_embeddings=True)
    scores = document_embeddings() @ vector
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
