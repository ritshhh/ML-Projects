import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from documents.retrieve import hybrid_search
from utils.helpers import load_config, get_config_path
config = load_config()
test_cases = config.get("TEST_CASES", {})


def evaluate_retrieval(test_cases:dict,vector_store:list,model) -> float:
    precision =  []
    for key,test_case in test_cases.items():
        expected_keywords = test_case["expected_keywords"]
        search_results = hybrid_search(query = test_case["question"], vector_store = vector_store, model = model)
        retrieved_text = " ".join([d["chunk"].lower() for d in search_results])
        keywords_found = [kw for kw in expected_keywords if kw.lower() in retrieved_text]
        precision.append(len(keywords_found) / len(expected_keywords))

    return np.mean(precision) # type: ignore


if __name__ == "__main__":
    from documents.loader import load_documents
    from documents.ingest import chunk_document
    from documents.embed import embed_chunks
    from documents.retrieve import build_store, hybrid_search
    from utils.helpers import load_sentencetransformer
    import numpy as np

    model_embedding, _ = load_sentencetransformer()

    # Build store
    documents = load_documents(get_config_path("DOCUMENTS_PATH"))
    chunks = []
    for doc in documents:
        for chunk in chunk_document(doc["text"]):
            chunks.append({"chunk": chunk, "source": doc["source"]})

    texts = [c["chunk"] for c in chunks]
    embeddings = embed_chunks(chunks=texts, model=model_embedding)
    vector_store = build_store(chunks=chunks, embeddings=embeddings)

    # Run eval
    score = evaluate_retrieval(test_cases, vector_store, model_embedding)
    print(f"\nOverall Retrieval Precision@K: {score:.2f}")