from app.data.devices import DOCUMENTS
from app.utils.bm25_index import sparse_rank
from app.utils.embeddings import dense_rank

def reciprocal_rank_fusion(*rankings: list[int], constant: int = 60) -> dict[int, float]:
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (constant + rank)
    return scores

def hybrid_search(query: str, k: int = 3) -> list[tuple[str, float]]:
    scores = reciprocal_rank_fusion(sparse_rank(query), dense_rank(query))
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    return [(DOCUMENTS[i], scores[i]) for i in ranked[:k]]
