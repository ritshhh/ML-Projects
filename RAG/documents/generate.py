import logging
from utils.helpers import load_prompts, llm_call

logger = logging.getLogger(__name__)


def generate(query: str, chunks: list):
     prompts = load_prompts()
     system_prompt = prompts["RAG_PROMPTS"]["SYSTEM_PROMPT"]
     user_prompt_template = prompts["RAG_PROMPTS"]["USER_PROMPT_TEMPLATE"]

     chunk = ""

     for dictionary in chunks:
          chunk = chunk + "\n" + dictionary["source"] + dictionary["chunk"]

     user_prompt_template = user_prompt_template.format(chunks=chunk, query=query)

     response = llm_call(user_prompt=user_prompt_template, system_prompt=system_prompt)

     return response