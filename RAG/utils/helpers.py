
import yaml
import openai
import os
from dotenv import load_dotenv
load_dotenv()


API_KEY = os.getenv("API_KEY")
ENDPOINT = os.getenv("ENDPOINT")
API_VERSION = os.getenv("API_VERSION")
MODEL = os.getenv("MODEL")
INPUT_TOKEN_COST = float(os.getenv("INPUT_TOKEN_COST", "0.00000175"))
OUTPUT_TOKEN_COST = float(os.getenv("OUTPUT_TOKEN_COST", "0.000015"))
TOKEN_COST_CURRENCY = os.getenv("TOKEN_COST_CURRENCY", "USD")

client = openai.AzureOpenAI(
api_key=API_KEY,
azure_endpoint=ENDPOINT,
api_version=API_VERSION,)

def load_yaml(yaml_path:str):
    with open(yaml_path,"r",encoding="utf-8") as f:
         return yaml.safe_load(f)

def llm_call(system_prompt : str,user_prompt : str,temperature = 0.5):

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            }
        ],
                temperature=temperature,
                stop=None,
            )

            return response.choices[0].message.content

def load_sentencetransformer():
    """
    returns models reuired for the pipeline i.e (model_embedding,model_encoder)
    """
    from sentence_transformers import SentenceTransformer,CrossEncoder
    model_embedding = SentenceTransformer('all-MiniLM-L6-v2')
    model_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return model_embedding,model_encoder