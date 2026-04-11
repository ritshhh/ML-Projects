import logging
logger = logging.getLogger(__name__)

def embed_chunks(chunks:list, model):
    encodings = model.encode(chunks)
    return encodings