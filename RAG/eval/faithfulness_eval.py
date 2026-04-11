import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
from utils.helpers import load_config, load_prompts, get_config_path
from documents.ingest import chunk_document
from documents.embed import embed_chunks
from documents.retrieve import build_store,cosine_similarity,search
from documents.generate import generate
from documents.retrieve import hybrid_search
from documents.loader import load_documents
from documents.retrieve import rerank
from utils.helpers import load_sentencetransformer
from utils.helpers import llm_call


config = load_config()
test_cases = config.get("TEST_CASES", {})
prompts = load_prompts()
model_embedding,model_encoder = load_sentencetransformer()

documents = load_documents(folder_path=get_config_path("DOCUMENTS_PATH"))
chunks = []
for doc in documents:
        chunk_list = chunk_document(doc["text"])
        for chunk in chunk_list:
            chunks.append({"chunk": chunk, "source": doc["source"]})

texts = [chunk["chunk"] for chunk in chunks]
embeddings = embed_chunks(chunks = texts ,model = model_embedding)
vector_store = build_store(chunks=chunks,embeddings = embeddings)

def evaluate_faithfulness(test_cases:dict,vector_store: list = vector_store,embedding_model = model_embedding,rerank_model = model_encoder) -> float:
    system_prompt = prompts["FAITHFULNESS_PROMPTS"]["SYSTEM_PROMPT"]
    user_prompt_template = prompts["FAITHFULNESS_PROMPTS"]["USER_PROMPT_TEMPLATE"]

    scores = []
    for _,test_case in test_cases.items():
        question = test_case["question"]
        retrieved = hybrid_search(query=question, vector_store=vector_store, model=model_embedding)
        reranked = rerank(query = question,chunks = retrieved,top_k= 5,model = model_encoder)
        result = generate(query=question, chunks=reranked)
        user_prompt = user_prompt_template.format(context = [chunk["chunk"] for chunk in reranked],answer = result)
        llm_eval = llm_call(system_prompt=system_prompt,user_prompt=user_prompt)
        parsed = json.loads(llm_eval) # type: ignore
        
        scores.append(parsed["score"])

    return np.mean(scores) # type: ignore

    

if __name__ == "__main__":
    score = evaluate_faithfulness(test_cases)
    print(f"\nFaithfulness Score: {score:.2f}") 