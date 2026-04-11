import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
from utils.helpers import load_sentencetransformer, load_config, load_prompts, get_config_path, llm_call
from documents.ingest import chunk_document
from documents.embed import embed_chunks
from documents.retrieve import build_store,cosine_similarity,search
from documents.generate import generate
from documents.retrieve import hybrid_search
from documents.loader import load_documents
from documents.retrieve import rerank

model_embeddings,model_encoder = load_sentencetransformer()
config = load_config()
prompts = load_prompts()
test_cases = config.get("TEST_CASES", {})

system_prompt_claim_extraction = prompts["HALLUCINATION_PROMPTS"]["CLAIM_EXTRACTION_SYSTEM"]
user_prompt_template_claim_extraction = prompts["HALLUCINATION_PROMPTS"]["CLAIM_EXTRACTION_TEMPLATE"]

system_prompt_verification = prompts["HALLUCINATION_PROMPTS"]["VERIFICATION_SYSTEM"]
user_prompt_template_verification = prompts["HALLUCINATION_PROMPTS"]["VERIFICATION_TEMPLATE"]

def evaluate_hallucination(test_cases:dict , vector_store: list,
                            embedding_model = model_embeddings,rerank_model = model_encoder)->float:
    documents = load_documents(folder_path=get_config_path("DOCUMENTS_PATH"))
    chunks = []
    for doc in documents:
            chunk_list = chunk_document(doc["text"])
            for chunk in chunk_list:
                chunks.append({"chunk": chunk, "source": doc["source"]})

    texts = [chunk["chunk"] for chunk in chunks]
    embeddings = embed_chunks(chunks = texts ,model = model_embeddings)
    vector_store = build_store(chunks=chunks,embeddings = embeddings)
    verdicts = []
    for _,test_case in test_cases.items():
        query = test_case["question"]
        retrieved = hybrid_search(query=query, vector_store=vector_store, model=model_embeddings)
        reranked = rerank(query = query,chunks = retrieved,top_k= 5,model = model_encoder)

        answer = generate(query=query, chunks=reranked)
        user_prompt_claim_extraction = user_prompt_template_claim_extraction.format(answer = answer)
        factual_claims = llm_call(system_prompt=system_prompt_claim_extraction,user_prompt=user_prompt_claim_extraction)
        factual_claims = json.loads(factual_claims) # type: ignore

        for claim in factual_claims["claims"]:
                user_prompt_verification = user_prompt_template_verification.format(claim = claim,context = [chunk["chunk"] for chunk in reranked])
                report = llm_call(system_prompt=system_prompt_verification,user_prompt=user_prompt_verification)
                report = json.loads(report)  # type: ignore
                verdicts.append(report["supported"])

    hallucination_rate = 1 - (sum(verdicts) / len(verdicts))

    return hallucination_rate


if __name__ == "__main__":
    documents = load_documents(folder_path=get_config_path("DOCUMENTS_PATH"))
    chunks = []
    for doc in documents:
        for chunk in chunk_document(doc["text"]):
            chunks.append({"chunk": chunk, "source": doc["source"]})

    texts = [chunk["chunk"] for chunk in chunks]
    embeddings = embed_chunks(chunks=texts, model=model_embeddings)
    vector_store = build_store(chunks=chunks, embeddings=embeddings)

    score = evaluate_hallucination(test_cases, vector_store)
    print(f"\nHallucination Rate: {score:.2f}")