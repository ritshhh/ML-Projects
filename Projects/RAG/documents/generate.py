import os
from utils.helpers import load_yaml
from utils.helpers import llm_call
import logging

def generate(query: str,chunks: list):
     config_path = r"config\config.yaml"
     config = load_yaml(yaml_path=config_path)
     prompts = load_yaml(yaml_path= config["PROMPTS_PATH"])
     system_prompt = prompts["RAG_PROMPTS"]["SYSTEM_PROMPT"]
     user_prompt_template = prompts["RAG_PROMPTS"]["USER_PROMPT_TEMPLATE"]

     chunk = ""

     for dictionary in chunks:
          chunk = chunk + "\n"  + dictionary["source"] +dictionary["chunk"]

          
     user_prompt_template = user_prompt_template.format(chunks = chunk,query = query)

     response = llm_call(user_prompt= user_prompt_template,system_prompt=system_prompt)

     return response