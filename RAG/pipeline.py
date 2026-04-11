import sys
import logging
logger = logging.getLogger(__name__)

from utils.helpers import setup_logging,validate_config, get_config_path
setup_logging()
validate_config()

from documents.ingest import chunk_document
from documents.embed import embed_chunks
from documents.retrieve import build_store,cosine_similarity,search
from documents.generate import generate
from documents.retrieve import hybrid_search
from documents.loader import load_documents
from documents.retrieve import rerank
from utils.helpers import load_sentencetransformer, get_config_path

model_embedding,model_encoder = load_sentencetransformer()

if __name__ == "__main__":
    print("RAG Pipeline ready. Type 'exit' to quit.")
    documents_path = get_config_path("DOCUMENTS_PATH")
    documents = load_documents(folder_path=documents_path)
    if not documents:
        logger.error(f"No documents found in {documents_path}. Add documents and restart.")
        sys.exit(1)
    chunks = []
    for doc in documents:
            chunk_list = chunk_document(doc["text"])
            for chunk in chunk_list:
                chunks.append({"chunk": chunk, "source": doc["source"]})
    if not chunks:
        logger.error("No chunks created. Check document content.")
        sys.exit(1)
    texts = [chunk["chunk"] for chunk in chunks]
    embeddings = embed_chunks(chunks = texts ,model = model_embedding)
    vector_store = build_store(chunks=chunks,embeddings = embeddings)

    logger.info(f"Loaded {len(documents)} documents, {len(chunks)} chunks.")
    logger.info("Pipeline ready.")
    while True:
        query = input("\nQuery: ")
        if not query.strip():
            print("Query cannot be empty. Please try again.")
            continue
        elif query.lower() == "exit":
            break
        elif len(query) > 1000:  # ~250 tokens
            print("Query too long. Please keep it under 1000 characters.")
            continue
        retrieved = hybrid_search(query=query, vector_store=vector_store, model=model_embedding)
        reranked = rerank(query = query,chunks = retrieved,top_k= 5,model = model_encoder)

        result = generate(query=query, chunks=reranked)
        print(result)