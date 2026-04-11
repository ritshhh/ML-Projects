import yaml
import openai
import os
import time
import sys
from functools import wraps
import logging
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(PROJECT_ROOT, ".env")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")

load_dotenv(ENV_PATH)
logger = logging.getLogger(__name__)

REQUIRED_ENV_VARS = [
    "API_KEY",
    "ENDPOINT", 
    "API_VERSION",
    "MODEL"
]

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


def normalize_path(path_value: str) -> str:
    return os.path.normpath(path_value.replace("\\", os.sep))


def load_yaml(yaml_path: str):
    with open(normalize_path(yaml_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> dict:
    return load_yaml(CONFIG_PATH)


def load_sentencetransformer():
    """
    returns models reuired for the pipeline i.e (model_embedding,model_encoder)
    """
    from sentence_transformers import SentenceTransformer,CrossEncoder
    model_embedding = SentenceTransformer('all-MiniLM-L6-v2')
    model_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return model_embedding,model_encoder

def get_path(relative_path: str) -> str:
    return os.path.normpath(os.path.join(PROJECT_ROOT, normalize_path(relative_path)))


def get_config_path(key: str, default: str | None = None) -> str:
    config = load_config()
    relative_path = config.get(key, default)
    if not relative_path:
        raise KeyError(f"Missing '{key}' in {CONFIG_PATH}")
    return get_path(relative_path)


def load_prompts() -> dict:
    return load_yaml(get_config_path("PROMPTS_PATH"))


def retry(max_attempts=3, backoff=2, exceptions=(Exception,)):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 0
            while attempt < max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    if attempt == max_attempts:
                        raise e
                    wait = backoff ** attempt
                    logger.warning(f"Attempt {attempt} failed: {e}. Retrying in {wait}s")
                    time.sleep(wait)
        return wrapper
    return decorator

@retry(max_attempts=3, backoff=2, exceptions=(openai.RateLimitError,openai.APITimeoutError,openai.APIConnectionError))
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


def setup_logging():
    log_file_path = get_config_path("LOG_FILE_PATH")
    log_dir = os.path.dirname(log_file_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file_path)
        ]
    )

def validate_config():
    missing = []
    for var in REQUIRED_ENV_VARS:
        if not os.getenv(var):
            missing.append(var)
    
    if missing:
        logger.error(f"Missing required environment variables: {missing}")
        logger.error("Check your .env file.")
        sys.exit(1)
    
    logger.info("Config validation passed.")