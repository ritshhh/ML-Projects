import numpy as np
import logging
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

def build_store(chunks: list[dict],embeddings):
    vector_store = []
    for i in range(0,len(chunks)):
        vector_store.append({"chunk": chunks[i]["chunk"], "embedding": embeddings[i],"source":chunks[i]["source"]})
    return vector_store

def cosine_similarity(a,b):
    dot_product = b @ a
    norms = np.linalg.norm(a) * np.linalg.norm(b, axis = 1)
    return dot_product/norms  

def search(query: str,vector_store:list,model,top_k = 3):
    query_embedding = model.encode(query)
    corpus_embedings = [x["embedding"] for x in vector_store]
    similarities = cosine_similarity(query_embedding,corpus_embedings)
    top_matches = sorted([(idx,score) for idx,score in enumerate(similarities)],
                         key= lambda x:x[1],reverse = True)[:top_k]
    result = [vector_store[i] for i,j in top_matches]
    
    return result

def bm25_search(query: str, vector_store : list, top_k: int = 3) -> list[dict]:
    """
     In production systems, you'd build the index once and reuse it across queries. 
     This is the same reason databases build indexes at insert time, not at query time.

    """
    store = [dictionary["chunk"].lower().split() for dictionary in vector_store]
    bm25 = BM25Okapi(store)
    query_list = query.lower().split()

    scores = bm25.get_scores(query_list)

    top_matches = sorted([(idx,score) for idx,score in enumerate(scores)],
                         key= lambda x:x[1],reverse = True)[:top_k]
    result = [vector_store[i] for i,j in top_matches]

    return result

def rrf(vector_results: list[dict], bm25_results: list[dict], top_k: int, k=60) -> list[dict]:
    
    pos1 = {d["chunk"]: i + 1 for i, d in enumerate(vector_results)}
    pos2 = {d["chunk"]: i + 1 for i, d in enumerate(bm25_results)}

    all_keys = set(pos1.keys()) | set(pos2.keys())

    scores = {
        x: (1/(k + pos1[x]) if x in pos1 else 0) +
           (1/(k + pos2[x]) if x in pos2 else 0)
        for x in all_keys
    }

    sorted_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    all_chunks = {d["chunk"]: d for d in vector_results + bm25_results}
    result = [all_chunks[x] for x, score in sorted_items]

    return result

def hybrid_search(query: str, vector_store: list, model,top_k:int = 20) -> list[dict]:
    vector_results = search(query = query,vector_store=vector_store,top_k=top_k,model=model)
    bm25_results = bm25_search(query = query,vector_store=vector_store)
    hybrid_results = rrf(vector_results=vector_results,bm25_results=bm25_results,top_k=top_k)

    return hybrid_results

def rerank(query: str,chunks: list[dict],top_k:int,model) -> list[dict]:
    rerank_list = [(f"{query}",x["chunk"]) for x in chunks]
    scores = model.predict(rerank_list)

    top_matches = sorted([(idx,score) for idx,score in enumerate(scores)],
           key = lambda x: x[1],reverse = True)[:top_k]
    results = [chunks[i] for i, j in top_matches] 

    return results