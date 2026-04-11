import nltk
import logging

logger = logging.getLogger(__name__)


def ensure_nltk_punkt():
    try:
        nltk.data.find("tokenizers/punkt")
        nltk.data.find("tokenizers/punkt_tab/english")
    except LookupError:
        logger.info("Downloading NLTK punkt tokenizer data...")
        nltk.download(["punkt", "punkt_tab"], quiet=True)


def chunk_document(file_content: str, chunk_size = 500, overlap = 50):
    """
    Chunks the file and returns a list of chunks
    """
    ensure_nltk_punkt()
    sentence_list = nltk.sent_tokenize(file_content)
    chunks = []
    chunk = ""
    for sentence in sentence_list:
        if len(chunk) <= chunk_size:
            chunk = chunk + sentence
        else:
            chunks.append(chunk)
            chunk = chunk[chunk_size - overlap:] + sentence

    chunks.append(chunk)
    return chunks