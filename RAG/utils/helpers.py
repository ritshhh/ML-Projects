import logging
import os
import sys
import time
from functools import lru_cache, wraps

import openai
import yaml
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(PROJECT_ROOT, ".env")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")

load_dotenv(ENV_PATH)
logger = logging.getLogger(__name__)

INPUT_TOKEN_COST = float(os.getenv("INPUT_TOKEN_COST", "0.00000175"))
OUTPUT_TOKEN_COST = float(os.getenv("OUTPUT_TOKEN_COST", "0.000015"))
TOKEN_COST_CURRENCY = os.getenv("TOKEN_COST_CURRENCY", "USD")


def normalize_path(path_value: str) -> str:
    return os.path.normpath(path_value.replace("\\", os.sep))


def load_yaml(yaml_path: str):
    with open(normalize_path(yaml_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_config() -> dict:
    return load_yaml(CONFIG_PATH)


def load_sentencetransformer():
    """
    returns models required for the pipeline i.e. (model_embedding, model_encoder)
    """
    from sentence_transformers import CrossEncoder, SentenceTransformer

    config = load_config()
    embedding_model_name = config.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rerank_model_name = config.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    model_embedding = SentenceTransformer(embedding_model_name)
    model_encoder = CrossEncoder(rerank_model_name)
    return model_embedding, model_encoder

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


def get_llm_provider() -> str:
    config = load_config()
    return os.getenv("LLM_PROVIDER", config.get("LLM_PROVIDER", "azure")).strip().lower()


def get_huggingface_provider() -> str:
    config = load_config()
    return os.getenv("HF_PROVIDER", config.get("HF_PROVIDER", "hf-inference")).strip().lower()


def get_huggingface_model() -> str:
    config = load_config()
    return os.getenv("HF_MODEL") or config.get("HF_MODEL") or os.getenv("MODEL", "katanemo/Arch-Router-1.5B")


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

@retry(max_attempts=3, backoff=2, exceptions=(Exception,))
def llm_call(system_prompt: str, user_prompt: str, temperature=None):
    config = load_config()
    provider = get_llm_provider()
    temperature = temperature if temperature is not None else config.get("GENERATION_TEMPERATURE", 0.5)
    max_new_tokens = config.get("MAX_NEW_TOKENS", 512)

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    if provider == "azure":
        client = openai.AzureOpenAI(
            api_key=os.getenv("API_KEY"),
            azure_endpoint=os.getenv("ENDPOINT"),
            api_version=os.getenv("API_VERSION"),
        )
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            temperature=temperature,
            stop=None,
        )
        return response.choices[0].message.content

    if provider in {"huggingface", "hf"}:
        hf_model = get_huggingface_model()
        hf_provider = get_huggingface_provider()
        hf_key = os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

        client_kwargs = {"model": hf_model, "provider": hf_provider}
        if hf_provider == "auto":
            client_kwargs["api_key"] = hf_key
        else:
            client_kwargs["token"] = hf_key

        client = InferenceClient(**client_kwargs)

        try:
            response = client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_new_tokens,
            )
            return response.choices[0].message.content
        except Exception as chat_error:
            prompt = f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
            try:
                return client.text_generation(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            except Exception as generation_error:
                raise RuntimeError(
                    f"Hugging Face model '{hf_model}' is not available through provider '{hf_provider}'. "
                    "Set HF_MODEL=katanemo/Arch-Router-1.5B for the free tier, or choose a model supported by your enabled providers."
                ) from generation_error

    raise ValueError(f"Unsupported LLM provider: {provider}")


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
        ],
        force=True,
    )

def validate_config():
    provider = get_llm_provider()
    missing = []

    if provider == "azure":
        required_env_vars = ["API_KEY", "ENDPOINT", "API_VERSION", "MODEL"]
        for var in required_env_vars:
            if not os.getenv(var):
                missing.append(var)
    elif provider in {"huggingface", "hf"}:
        if not get_huggingface_model():
            missing.append("HF_MODEL")
        if not (os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")):
            logger.warning("No Hugging Face token found. Public free-tier inference may be rate-limited.")
    else:
        missing.append("LLM_PROVIDER must be 'azure' or 'huggingface'")

    if missing:
        logger.error(f"Missing required configuration: {missing}")
        logger.error("Check your .env file and config/config.yaml.")
        sys.exit(1)

    logger.info(f"Config validation passed for provider: {provider}")