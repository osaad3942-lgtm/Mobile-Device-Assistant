from functools import lru_cache
from rank_bm25 import BM25Okapi
from app.data.devices import DOCUMENTS

def tokenize(text: str) -> list[str]:
    return text.lower().split()

@lru_cache(maxsize=1)
def get_index():
    return BM25Okapi([tokenize(doc) for doc in DOCUMENTS])

def sparse_rank(query: str) -> list[int]:
    scores = get_index().get_scores(tokenize(query))
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
