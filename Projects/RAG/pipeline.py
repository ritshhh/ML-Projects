import warnings
from documents.ingest import chunk_document
from documents.embed import embed_chunks
from documents.retrieve import build_store,cosine_similarity,search
from documents.generate import generate
from documents.retrieve import hybrid_search
from documents.loader import load_documents
from documents.retrieve import rerank
from utils.helpers import load_sentencetransformer

model_embedding,model_encoder = load_sentencetransformer()

if __name__ == "__main__":
    print("RAG Pipeline ready. Type 'exit' to quit.")
    documents = load_documents(folder_path="files")
    chunks = []
    for doc in documents:
            chunk_list = chunk_document(doc["text"])
            for chunk in chunk_list:
                chunks.append({"chunk": chunk, "source": doc["source"]})

    texts = [chunk["chunk"] for chunk in chunks]
    embeddings = embed_chunks(chunks = texts ,model = model_embedding)
    vector_store = build_store(chunks=chunks,embeddings = embeddings)

    while True:
        query = input("\nQuery: ")
        if query.lower() == "exit":
            break
        retrieved = hybrid_search(query=query, vector_store=vector_store, model=model_embedding)
        reranked = rerank(query = query,chunks = retrieved,top_k= 5,model = model_encoder)

        result = generate(query=query, chunks=reranked)
        print(result)